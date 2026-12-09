# SPDX-License-Identifier: Apache-2.0
"""CPU verification for upper_cam_f32 and upper_rayleigh_f32 AD overlay specs, coverage, and math."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.skip(reason="Recast WOOF folds the hex model's package, not the overlay sources under ad/kset/")

import importlib.util
import json
from pathlib import Path

from woof.hex.ad.record import coverage

OVERLAY_DIR = Path(__file__).resolve().parents[1] / "ad" / "kset" / "upper_damping_overlay"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_upper_damping_fd_and_adjoint_dot_cpu():
    ver = _load("verify_upper_damping_ad", OVERLAY_DIR / "verify_upper_damping_ad.py")
    res = ver.verify_cpu(seed=7)
    assert res["upper_cam_f32"]["pass"], res
    assert res["upper_rayleigh_f32"]["pass"], res
    assert res["upper_cam_f32"]["dot_rel"] < 1e-12, res
    assert res["upper_rayleigh_f32"]["dot_rel"] < 1e-6, res


def test_overlay_merges_cleanly_onto_stock_kernels_json(tmp_path):
    builder = _load("build_overlay", OVERLAY_DIR / "build_overlay.py")
    stock = tmp_path / "stock"
    (stock / "specs").mkdir(parents=True)
    (stock / "cubins").mkdir(parents=True)
    (stock / "specs" / "dummy.json").write_text("{}", encoding="utf-8")
    (stock / "cubins" / "dummy.fatbin").write_bytes(b"DUMMY")
    (stock / "kernels.json").write_text(
        json.dumps({"schema": "ad.e2e.kernel-set/v1", "kernels": [{"function": "dummy", "class": "rowed"}]}),
        encoding="utf-8",
    )
    out = tmp_path / "merged"
    rec = builder.merge_overlay(stock / "kernels.json", OVERLAY_DIR, out)
    assert rec["registry_rows_before"] == 1
    assert rec["registry_rows_after"] == 3
    assert rec["added_rows"] == ["upper_cam_f32", "upper_rayleigh_f32"]

    merged = json.loads((out / "kernels.json").read_text(encoding="utf-8"))
    rows = {r["function"]: r for r in merged["kernels"]}
    assert set(rows) == {"dummy", "upper_cam_f32", "upper_rayleigh_f32"}
    for fn in ("upper_cam_f32", "upper_rayleigh_f32"):
        spec_rel = rows[fn]["derivative"]["spec"]["path"]
        spec_file = out / spec_rel
        assert spec_file.is_file()
        spec = json.loads(spec_file.read_text(encoding="utf-8"))
        assert spec["launch_abi"]["schema"] == "ad.entry/v1"
        assert set(spec["launch_abi"]["entries"]) == {"tl", "ad"}
    assert (out / "cubins" / "dummy.fatbin").read_bytes() == b"DUMMY"


def test_coverage_covers_upper_damping_and_cupy_bool_reductions():
    for kind in ("upper_cam_f32", "upper_rayleigh_f32", "cupy_any", "cupy_all"):
        assert coverage.why_covered(kind) is not None, f"{kind} must be covered"
