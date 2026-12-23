"""WOOF-RDA CLI, receipt verifier, import integrity, and the import allow-list."""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT
PKG_ROOT = SRC_ROOT / "woof_rda"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from woof_rda import cli, doctor, receipt
from woof_rda.errors import InsufficientVramError, MissingDataError, RefusedInputError


def _run_cli(*args: str):
    return subprocess.run(
        [sys.executable, "-m", "woof_rda.cli", *args],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(SRC_ROOT)},
    )


# 1. Guard: woof_rda/ imports only the standard library, itself and a short list of named packages, and
#    carries no hardcoded workspace paths.
ALLOWED_THIRD_PARTY = {
    "numpy", "scipy", "netCDF4", "yaml", "PIL", "requests", "urllib3",
    "cupy", "cupyx", "woof", "eccodes", "woof_rda",
    # the optional `torch` extra (woof_rda/torch_model only, imported lazily): the forecast model's framework, its
    # model hub and the ERA5 store reader; none of them assimilates data.
    "torch", "transformers", "xarray",
}


def test_no_outside_da_framework_imports():
    """Every import in woof_rda/ is the standard library, woof_rda itself or a package on ALLOWED_THIRD_PARTY:
    no outside data assimilation framework can be imported without this list changing."""
    stdlib = set(getattr(sys, "stdlib_module_names", set()))
    py_files = sorted(PKG_ROOT.rglob("*.py"))
    assert len(py_files) >= 20
    violations = []
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for name in names:
                top = name.split(".")[0]
                if top not in stdlib and top not in ALLOWED_THIRD_PARTY:
                    violations.append(f"{pf.relative_to(REPO_ROOT)}:{node.lineno} import {name}")
    assert violations == [], f"imports outside the allowed list: {violations}"


def test_no_workspace_paths_in_src_and_configs():
    """No hardcoded /workspace or /opt/woof paths in woof_rda/ source and recipes."""
    ws_violations = []
    for f in sorted(PKG_ROOT.rglob("*")):
        if not f.is_file() or f.suffix not in (".py", ".yaml", ".yml", ".json"):
            continue
        txt = f.read_text(encoding="utf-8")
        for idx, line in enumerate(txt.splitlines(), 1):
            if "/workspace/" in line or "/opt/woof" in line:
                ws_violations.append(f"{f.relative_to(REPO_ROOT)}:{idx}: {line.strip()[:120]}")
    assert ws_violations == [], "Hardcoded workspace/opt paths found in woof_rda/:\n" + "\n".join(ws_violations)


def test_all_internal_woof_rda_imports_and_symbols_resolve():
    """AST-verifies every import across woof_rda/:
    1) Zero broken bare local imports (only stdlib, allowed 3rd-party, or woof_rda.*),
    2) Every imported module file and symbol name resolves on disk,
    3) No undefined SRC_DIR references in fast/cycle_driver.py."""
    stdlib = set(getattr(sys, "stdlib_module_names", set()))
    allowed_3p = ALLOWED_THIRD_PARTY
    exports = {}
    for pf in sorted(PKG_ROOT.rglob("*.py")):
        mod_parts = pf.relative_to(SRC_ROOT).with_suffix("").parts
        mod_name = ".".join(mod_parts[:-1] if mod_parts[-1] == "__init__" else mod_parts)
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        names = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        names.add(t.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    names.add(a.asname or a.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    names.add(a.asname or a.name.split(".")[0])
        exports[mod_name] = names

    missing = []
    bad_bare = []
    for pf in sorted(PKG_ROOT.rglob("*.py")):
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        rel_pkg = pf.relative_to(SRC_ROOT).with_suffix("").parts
        cur_pkg = rel_pkg[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    if top not in stdlib and top not in allowed_3p:
                        bad_bare.append(f"{pf.relative_to(REPO_ROOT)}:{node.lineno} import {a.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base = cur_pkg[: len(cur_pkg) - (node.level - 1)]
                    parts = list(base) + (node.module.split(".") if node.module else [])
                    target = ".".join(parts)
                elif node.module and node.module.startswith("woof_rda"):
                    target = node.module
                elif node.module:
                    top = node.module.split(".")[0]
                    if top not in stdlib and top not in allowed_3p:
                        bad_bare.append(f"{pf.relative_to(REPO_ROOT)}:{node.lineno} from {node.module}")
                    continue
                else:
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    sub_target = f"{target}.{alias.name}"
                    if target in exports and alias.name in exports[target]:
                        continue
                    if sub_target in exports:
                        continue
                    missing.append(f"{pf.relative_to(REPO_ROOT)}:{node.lineno} from {target} import {alias.name}")

    assert bad_bare == [], f"Unexpected bare/unqualified imports detected:\n" + "\n".join(bad_bare)
    assert missing == [], f"Broken internal symbol imports detected:\n" + "\n".join(missing)
    cd_src = (PKG_ROOT / "engines" / "fast" / "cycle_driver.py").read_text(encoding="utf-8")
    assert "SRC_DIR" not in cd_src, "Undefined SRC_DIR reference found in cycle_driver.py."


# 2. woof-rda doctor tests
def test_cli_doctor_json_passes_locked_configs():
    r = _run_cli("doctor", "--json")
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    assert doc["package"] == "woof-rda"
    assert doc["configs_locked_ok"] is True
    assert doc["standalone_zero_external_da_framework"] is True
    assert set(doc["configs"].keys()) == {
        "fast_2026-12-07.yaml",
        "4dvar_hrrr_2026-12-07.yaml",
        "4dvar_hrrr_2025-table_morning.yaml",
        "4dvar_hrrr_2025-table_daytime.yaml",
        "4dvar_rrfs_2026-12-07.yaml",
    }


def test_doctor_reports_every_requirement_this_distribution_declares():
    """eccodes was declared in 1.2.3 and never checked: without it the HRRR wind background is skipped."""
    project = tomllib.loads((SRC_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

    def names(requirements):
        return {re.match(r"[A-Za-z0-9_.-]+", text).group(0) for text in requirements}

    extras = project["optional-dependencies"]
    assert set(doctor.DEPENDENCIES) == names(project["dependencies"]) | names(extras["gpu"])
    assert set(doctor.TORCH_EXTRA) == names(extras["torch"])
    assert set(extras) == {"gpu", "dev", "torch"}, "teach woof_rda.doctor the new extra"

    report = doctor.run_doctor()
    assert set(report["dependencies"]) == {*doctor.DEPENDENCIES.values(), "woof.hex"}
    assert set(report["torch_extra"]) == names(extras["torch"])


def test_doctor_says_what_a_missing_eccodes_costs():
    real = doctor._check_module

    def without_eccodes(name):
        return {"available": False, "error": "ModuleNotFoundError"} if name == "eccodes" else real(name)

    with mock.patch.object(doctor, "_check_module", side_effect=without_eccodes):
        report = doctor.run_doctor()
    assert any("eccodes" in line and "HRRR wind background" in line for line in report["warnings"])
    text = doctor.format_doctor_report(report)
    assert "- eccodes: MISSING" in text and "[torch] extra" in text


def test_doctor_strict_vram_refusal_rc5():
    with mock.patch.object(doctor, "query_nvidia_gpus", return_value=[]):
        with pytest.raises(InsufficientVramError) as exc:
            doctor.run_doctor(engine="4dvar", strict=True)
        assert exc.value.exit_code == 5


# 3. woof-rda verify-receipt tests
def test_cli_verify_receipt_passes_valid_and_rejects_mrms_rc3(tmp_path):
    good = tmp_path / "good_fourdvar.json"
    good.write_text(json.dumps({
        "recipe_version": "4dvar_rrfs_2026-12-07",
        "recipe_sha256": "a" * 64,
        "inner_window_differentiated_physics": ["MPAS-A", "Smooth TEMPO", "PBL", "LSM", "Rad"],
        "inner_window_omitted_physics": [],
        "mrms_files_opened": [],
        "Jo_mrms_z": 0.0,
        "include_mrms": False,
        "degraded": False,
        "wengert_hits": 0,
        "host_snap_spills": 0,
        "da_process_exited_before_forecast": True,
    }), encoding="utf-8")
    r_ok = _run_cli("verify-receipt", str(good), "--json")
    assert r_ok.returncode == 0, r_ok.stderr
    assert json.loads(r_ok.stdout)["ok"] is True

    # a run whose tape went to host memory (209,703 snapshots on a 32 GB card) is a good receipt
    spilled = tmp_path / "spilled.json"
    spilled.write_text(json.dumps({**json.loads(good.read_text(encoding="utf-8")), "host_snap_spills": 209703}), encoding="utf-8")
    r_sp = _run_cli("verify-receipt", str(spilled), "--json")
    assert r_sp.returncode == 0, r_sp.stderr

    bad = tmp_path / "bad_mrms.json"
    bad.write_text(json.dumps({
        "recipe_version": "4dvar_rrfs_2026-12-07",
        "recipe_sha256": "a" * 64,
        "inner_window_differentiated_physics": ["MPAS-A"],
        "inner_window_omitted_physics": [],
        "mrms_files_opened": ["/tmp/mrms_3d.nc"],
        "Jo_mrms_z": 100.0,
        "degraded": False,
        "wengert_hits": 0,
        "host_snap_spills": 0,
        "da_process_exited_before_forecast": True,
    }), encoding="utf-8")
    r_bad = _run_cli("verify-receipt", str(bad))
    assert r_bad.returncode == 3
    assert "Traceback" not in r_bad.stderr
    assert len([ln for ln in r_bad.stderr.splitlines() if ln.strip()]) == 1

    r_miss = _run_cli("verify-receipt", str(tmp_path / "does_not_exist.json"))
    assert r_miss.returncode == 4
    assert "Traceback" not in r_miss.stderr


# 4. CLI refusal exit codes 3 / 4 / 5 (one line on stderr, no traceback)
def test_cli_refusal_exit_codes_3_4_5_single_line_no_traceback(tmp_path):
    # rc=3: invalid engine
    r3a = _run_cli("run", "--engine", "bogus", "--background", "rrfs")
    assert r3a.returncode == 3
    assert "Traceback" not in r3a.stderr
    assert len([ln for ln in r3a.stderr.splitlines() if ln.strip()]) == 1

    # rc=3: out-of-CONUS bounds for the 4dvar engine
    r3b = _run_cli(
        "run", "--engine", "4dvar", "--background", "rrfs",
        "--start", "2026-12-06T19:00:00Z",
        "--center=51.5,-0.12", "--bounds=-2.0,2.0,50.0,53.0",
        "--out-dir", str(tmp_path / "out_uk"),
    )
    assert r3b.returncode == 3
    assert "Traceback" not in r3b.stderr
    assert len([ln for ln in r3b.stderr.splitlines() if ln.strip()]) == 1

    # rc=4: missing mesh receipt
    r4 = _run_cli(
        "run", "--engine", "4dvar", "--background", "rrfs",
        "--start", "2026-12-06T19:00:00Z",
        "--out-dir", str(tmp_path / "out_no_mesh"),
    )
    assert r4.returncode == 4
    assert "Traceback" not in r4.stderr
    assert len([ln for ln in r4.stderr.splitlines() if ln.strip()]) == 1

    # rc=3: a mesh receipt that gives no cells (the card check is sized from the mesh)
    empty_rec = tmp_path / "rec_empty.json"; empty_rec.write_text("{}", encoding="utf-8")
    r3c = _run_cli(
        "run", "--engine", "4dvar", "--background", "rrfs",
        "--start", "2026-12-06T19:00:00Z",
        "--mesh-receipt", str(empty_rec),
        "--obs-dir", str(tmp_path),
        "--max-vram-gib", "12",
        "--out-dir", str(tmp_path / "out_empty"),
    )
    assert r3c.returncode == 3
    assert "Traceback" not in r3c.stderr
    assert len([ln for ln in r3c.stderr.splitlines() if ln.strip()]) == 1

    # rc=5: insufficient VRAM cap (--max-vram-gib 12 for a 2,000,000-cell mesh)
    dummy_rec = tmp_path / "rec.json"
    dummy_rec.write_text('{"nCells": 2000000, "nVertLevels": 59}', encoding="utf-8")
    dummy_obs = tmp_path / "obs"; dummy_obs.mkdir()
    r5 = _run_cli(
        "run", "--engine", "4dvar", "--background", "rrfs",
        "--start", "2026-12-06T19:00:00Z",
        "--mesh-receipt", str(dummy_rec),
        "--obs-dir", str(dummy_obs),
        "--max-vram-gib", "12",
        "--out-dir", str(tmp_path / "out_vram"),
    )
    assert r5.returncode == 5
    assert "Traceback" not in r5.stderr
    assert len([ln for ln in r5.stderr.splitlines() if ln.strip()]) == 1


def test_cli_background_mismatch_and_unsupported_flag_rc3(tmp_path):
    r_mis = _run_cli(
        "run", "--engine", "4dvar", "--background", "hrrr",
        "--config", "4dvar_rrfs_2026-12-07.yaml",
        "--start", "2026-12-06T19:00:00Z", "--out-dir", str(tmp_path / "o1"),
    )
    assert r_mis.returncode == 3
    assert "BACKGROUND MISMATCH" in r_mis.stderr

    r_flag = _run_cli(
        "run", "--engine", "4dvar", "--background", "rrfs",
        "--skip-ctrl", "--start", "2026-12-06T19:00:00Z", "--out-dir", str(tmp_path / "o2"),
    )
    assert r_flag.returncode == 3
    assert "UNSUPPORTED FLAG" in r_flag.stderr


def test_verify_receipt_fast_shape_and_hex_validation(tmp_path):
    # A fast engine receipt with provenance.yaml_sha256 passes.
    fast_ok = tmp_path / "fast_ok.json"
    fast_ok.write_text(json.dumps({
        "schema": "woof-rda-fast-cycle-receipt/1",
        "mrms_files_opened_analysis": [],
        "provenance": {"yaml_sha256": "0123456789abcdef" * 4},
    }), encoding="utf-8")
    res = receipt.verify_cycle_receipt(fast_ok)
    assert res["ok"] is True and res["engine"] == "fast"

    # Non-hex 64-char hash must be refused (rc=3).
    bad_hex = tmp_path / "bad_hex.json"
    bad_hex.write_text(json.dumps({
        "mrms_files_opened_analysis": [],
        "config_sha256": "z" * 64,
    }), encoding="utf-8")
    with pytest.raises(RefusedInputError) as e_hex:
        receipt.verify_cycle_receipt(bad_hex)
    assert e_hex.value.exit_code == 3

    # Malformed Jo_mrms_z must raise RefusedInputError (not TypeError/ValueError)
    bad_num = tmp_path / "bad_num.json"
    bad_num.write_text(json.dumps({
        "mrms_files_opened_analysis": [],
        "config_sha256": "a" * 64,
        "Jo_mrms_z": "not-a-number",
    }), encoding="utf-8")
    with pytest.raises(RefusedInputError):
        receipt.verify_cycle_receipt(bad_num)


def test_cli_build_obs_invalid_args_rc3_and_returns_int():
    r = _run_cli("build-obs", "--bogus-flag")
    assert r.returncode == 3
    assert "Traceback" not in r.stderr
    from woof_rda.obs import build_cycle_obs as B
    with mock.patch.object(B, "build_archive_cycle_obs", return_value={"ok": True}):
        rc = cli.main(["build-obs", "--t0", "2026-12-06T19:00:00Z", "--bounds=-92,-81,29,37", "--out-dir", "."])
    assert rc == 0 and isinstance(rc, int)


def test_doctor_prints_the_budget_of_a_mesh_and_says_when_it_does_not_fit():
    from woof_rda.doctor import format_doctor_report

    base = dict(version="x", python="3", platform="p", configs_locked_ok=True, configs={}, dependencies={}, torch_extra={}, gpus=[], warnings=[])
    mesh = dict(cells=35866, levels=59, need_gib=10.26, smallest_budget_gib=10.26, budget_gib=14.9, fits=True, refusal=None)
    text = format_doctor_report(dict(base, sku_assessment={"selected_gpu": {"index": 0}, "fourdvar_mesh": mesh}))
    assert "35,866 cells x 59 levels: smallest --max-vram-gib 10.3" in text and "fits: up to 14.9 GiB" in text
    mesh.update(fits=False, refusal="20.52 GiB free; the mesh keeps 25.9 GiB")
    assert "DOES NOT FIT: 20.52 GiB free" in format_doctor_report(dict(base, sku_assessment={"selected_gpu": {"index": 0}, "fourdvar_mesh": mesh}))


def test_a_window_unstable_at_every_step_ends_with_six(monkeypatch, capsys):
    from woof_rda import cli
    from woof_rda.engines.window_steps import WindowUnstableError

    def fail(rest):
        raise WindowUnstableError("the 4D-Var window is unstable at every step tried (20, 15, 12 s)")

    monkeypatch.setattr(cli, "_cmd_run", fail)
    assert cli.main(["run"]) == 6 and "ERROR (rc=6)" in capsys.readouterr().err
