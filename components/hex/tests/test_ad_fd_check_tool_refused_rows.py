# SPDX-License-Identifier: Apache-2.0
"""tools/ad/compiled_reverse_fd_check.py keeps a size whose perturbed forward the engine refuses as a refused row and
always writes fd.json.

THE BREAKAGE IT PREVENTS: run as documented (default sizes 1e-2, 1e-3, 1e-4) on a 120 km start of 2026-12-08, the
first perturbed forward (rho, eps 1e-2) was refused by the engine's validation flag (FloatingPointError, 21,105
non-finite cells after two steps), the tool stopped in a traceback with rc 1 and wrote no fd.json, while 1e-3 and
1e-4 ran (rho 1.000205). No card: the engine, the dycore and CuPy are stand-ins whose forward refuses any state moved
by more than a set amount, as the engine's flag refused the 1e-2 rho state."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "ad" / "compiled_reverse_fd_check.py"
SHAPE = (3, 6)   # levels x cells


def _tool():
    spec = importlib.util.spec_from_file_location("compiled_reverse_fd_check_under_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _base() -> dict:
    rng = np.random.default_rng(3)
    b = {"rho": (1.0 + 0.1 * rng.random(SHAPE)).astype(np.float32),
         "rho_theta": (300.0 + rng.random(SHAPE)).astype(np.float32),
         "rho_u": rng.standard_normal(SHAPE).astype(np.float32),
         "rho_w": rng.standard_normal(SHAPE).astype(np.float32),
         "scalars": (1e-3 * rng.random((2,) + SHAPE)).astype(np.float32),
         "_time_seconds": np.zeros(1)}
    return b


class _Dycore:
    """J = mean of rho_theta / rho over the masked cells after the steps (the state does not evolve); a state whose
    rho moved from the start by more than LIMIT anywhere is refused as the engine's flag refuses it."""
    LIMIT = 2e-4

    def __init__(self, base):
        self.base = base
        self.ncells = SHAPE[1]
        self.snap = base
        self.atmosphere = None

    def step_device(self):
        if float(np.max(np.abs(self.snap["rho"].astype(np.float64) - self.base["rho"]))) > self.LIMIT:
            raise FloatingPointError("v8.4.1 CUDA validation flag refused the outer step before publish: flag=1, "
                                     "time_seconds=120.0")
        state = types.SimpleNamespace(rho=self.snap["rho"], rho_theta=self.snap["rho_theta"])
        return types.SimpleNamespace(atmosphere=types.SimpleNamespace(state=state))


def _stubs(monkeypatch, base, dycore):
    cp = types.ModuleType("cupy")
    cp.asnumpy = np.asarray
    cp.cuda = types.SimpleNamespace(Stream=types.SimpleNamespace(null=types.SimpleNamespace(synchronize=lambda: None)))
    cp.get_default_memory_pool = lambda: types.SimpleNamespace(total_bytes=lambda: 0)
    monkeypatch.setitem(sys.modules, "cupy", cp)

    engine = types.ModuleType("woof.hex.ad.compiled.engine")

    def restore(dyc, snap, rebuild_saved=True):
        dyc.snap = snap

    def revolve(dyc, cache, b, steps, seed, **kw):
        return {k: np.ones(b[k].shape) * 1e-3 for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}, \
            {"n_nan": 0}
    engine.restore_dycore_state = restore
    engine.run_dycore_revolve_adjoint = revolve
    import woof.hex.ad.compiled as package
    monkeypatch.setitem(sys.modules, "woof.hex.ad.compiled.engine", engine)
    monkeypatch.setattr(package, "engine", engine, raising=False)

    from woof.hex import ad_doors as d
    from woof.hex.ad.compiled import door as cd
    monkeypatch.setattr(cd, "_limited_area", lambda path: False)
    monkeypatch.setattr(cd, "_build", lambda ns: (dycore, None, base, 60.0, SHAPE[0]))
    monkeypatch.setattr(cd, "_geometry", lambda dyc, grid: {})
    monkeypatch.setattr(d, "select_cells", lambda geometry, box, circle: (np.arange(3), "circle"))
    monkeypatch.setattr(d, "parse_levels", lambda words, levels: [0, 1])


def _run(monkeypatch, tmp_path, *words):
    base = _base()
    _stubs(monkeypatch, base, _Dycore(base))
    monkeypatch.setattr(sys, "argv", ["compiled_reverse_fd_check.py", "--grid", "g.nc", "--init", "i.nc",
                                      "--out", str(tmp_path / "fd"), "--minutes", "2", *words])
    rc = _tool().main()
    return rc, json.loads((tmp_path / "fd" / "fd.json").read_text(encoding="utf-8"))


def test_the_documented_sizes_write_fd_json_with_the_refused_size_named(monkeypatch, tmp_path):
    rc, doc = _run(monkeypatch, tmp_path)   # the documented form: default --eps 1e-2,1e-3,1e-4
    assert rc == 0
    refused = [r for r in doc["rows"] if "refused" in r]
    assert refused and all(r["eps"] == 1e-2 for r in refused)
    assert {r["block"] for r in refused} >= {"rho", "all"}
    assert all("validation flag refused" in r["refused"] for r in refused)
    assert doc["refused_rows"] == len(refused)
    ran = [r for r in doc["rows"] if "refused" not in r]
    assert {(r["block"], r["eps"]) for r in ran} >= {("rho", 1e-3), ("rho", 1e-4), ("all", 1e-4)}
    assert all(np.isfinite(r["fd"]) for r in ran)
    assert len(doc["rows"]) == 6 * 3   # every block at every size, refused or not


def test_sizes_the_forward_survives_refuse_nothing(monkeypatch, tmp_path):
    rc, doc = _run(monkeypatch, tmp_path, "--eps", "1e-3,1e-4")
    assert rc == 0 and doc["refused_rows"] == 0 and len(doc["rows"]) == 12


def test_a_non_finite_j_is_refused_not_divided(monkeypatch, tmp_path):
    def nan_step(self):
        state = types.SimpleNamespace(rho=self.snap["rho"], rho_theta=self.snap["rho_theta"] * np.nan
                                      if self.snap is not self.base else self.snap["rho_theta"])
        return types.SimpleNamespace(atmosphere=types.SimpleNamespace(state=state))
    monkeypatch.setattr(_Dycore, "step_device", nan_step)
    rc, doc = _run(monkeypatch, tmp_path, "--eps", "1e-4")
    assert rc == 0 and doc["refused_rows"] == 6
    assert all("J is not finite" in r["refused"] for r in doc["rows"])


@pytest.mark.skip(reason="Recast WOOF folds the hex model's package, not its source-package manifest (MANIFEST.in)")
def test_the_tool_ships_in_the_source_package():
    manifest = (Path(__file__).resolve().parents[1] / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    assert "graft tools" in manifest
