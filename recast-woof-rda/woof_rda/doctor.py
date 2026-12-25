"""Environment, GPU VRAM, config lock, and runtime health diagnostics (`woof-rda doctor`)."""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__, vram_need
from .config import load_and_validate_config, load_config_lock_table, verify_config_sha256
from .configs import CONFIGS_DIR
from .errors import InsufficientVramError, MissingDataError, RefusedInputError

#: What a working install imports: every requirement recast-woof-rda declares, by the name ``import`` uses, then
#: CuPy (the ``gpu`` extra) and the hex engine inside recast-woof. tests/test_cli_and_guards.py holds this table and
#: the next one to pyproject.toml, so a requirement added there cannot be missing here.
DEPENDENCIES: Dict[str, str] = {
    "numpy": "numpy", "scipy": "scipy", "netCDF4": "netCDF4", "PyYAML": "yaml", "Pillow": "PIL",
    "requests": "requests", "eccodes": "eccodes", "cupy-cuda12x": "cupy", "recast-woof": "woof",
}
#: The ``torch`` extra (`woof rda torch-4dvar`, `woof rda torch-frames`); every other command runs without it.
TORCH_EXTRA: Dict[str, str] = {
    "torch": "torch", "transformers": "transformers", "safetensors": "safetensors", "xarray": "xarray",
    "zarr": "zarr", "gcsfs": "gcsfs",
}


def query_nvidia_gpus() -> List[Dict[str, Any]]:
    """Query local NVIDIA GPUs via nvidia-smi (returns [] if unavailable)."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,compute_cap,uuid",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=120.0,     # on a busy machine with eight cards the answer takes ten seconds and more
        )
    except Exception:
        return []
    gpus: List[Dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            try:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "total_gib": round(float(parts[2]) / 1024.0, 2),
                        "free_gib": round(float(parts[3]) / 1024.0, 2),
                        "compute_cap": parts[4],
                        "uuid": parts[5] if len(parts) > 5 else None,
                    }
                )
            except ValueError:
                continue
    return gpus


def _check_module(name: str) -> Dict[str, Any]:
    try:
        mod = importlib.import_module(name)
        return {"available": True, "version": getattr(mod, "__version__", "unknown")}
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def _installed_version(distribution: str) -> Optional[str]:
    """A distribution's installed version from its metadata (nothing is imported), or None."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_doctor(
    *,
    engine: Optional[str] = None,
    gpu_id: Optional[int] = None,
    strict: bool = False,
    mesh_receipt: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run comprehensive standalone health check of WOOF-RDA installation and hardware.

    With ``mesh_receipt`` the 4dvar check sizes the card's need from that mesh (``woof_rda.vram_need``)."""
    locks = load_config_lock_table()
    config_checks: Dict[str, Any] = {}
    all_configs_ok = True
    for fname in sorted(locks.keys()):
        p = CONFIGS_DIR / fname
        try:
            sha = verify_config_sha256(p, strict_builtin=True)
            eng_guess = "4dvar" if fname.startswith("4dvar") else "fast"
            src_guess = "rrfs" if "rrfs" in fname else "hrrr"
            load_and_validate_config(eng_guess, background=src_guess, config_arg=p, verify_lock=True)
            config_checks[fname] = {"ok": True, "sha256": sha}
        except Exception as exc:
            all_configs_ok = False
            config_checks[fname] = {"ok": False, "error": str(exc)}

    deps = {
        pkg: _check_module(pkg)
        for pkg in (*DEPENDENCIES.values(), "woof.hex")
    }
    # Read from metadata, not imported: importing PyTorch and transformers takes seconds nobody asked for here.
    torch_extra = {name: _installed_version(name) for name in TORCH_EXTRA}
    gpus = query_nvidia_gpus()

    fp32_env = {
        k: os.environ.get(k)
        for k in (
            "WOOF_SATMEDMF_FAST_FLOAT",
            "WOOF_SATMEDMF_SCALAR_PROMOTE",
            "WOOF_SAS_FAST_FLOAT",
            "WOOF_HEX_NUMERICS",
        )
    }

    sku_assessment: Dict[str, Any] = {}
    if gpus:
        if gpu_id is not None:
            from .devices import find_card

            target = find_card(gpus, gpu_id)
        else:
            target = gpus[0]
        if target is not None:
            threads = vram_need.card_threads(target.get("uuid"), target.get("compute_cap"))
            sku_assessment = {
                "selected_gpu": target,
                "gpu_missing": False,
                "fourdvar_96gb_ready": target["free_gib"] >= 80.0,
                "fourdvar_max_cells_59_levels": vram_need.max_cells(target["free_gib"], threads=threads),
                "fast_32gb_ready": target["free_gib"] >= 28.6,
                "low_fp64_blackwell_guard_needed": target["compute_cap"] in ("10.3", "12.0"),
            }
            if mesh_receipt is not None:
                n_cells, n_levels = vram_need.mesh_size(mesh_receipt)
                refusal, budget, need = vram_need.admit(target["free_gib"], n_cells, n_levels, threads=threads)
                sku_assessment["fourdvar_mesh"] = {
                    "cells": n_cells, "levels": n_levels, "need_gib": round(need, 2),
                    "budget_gib": round(budget, 2), "smallest_budget_gib": round(need, 2), "fits": refusal is None, "refusal": refusal,
                }
        else:
            sku_assessment = {
                "selected_gpu": None,
                "gpu_missing": True,
                "requested_gpu_id": gpu_id,
                "fourdvar_96gb_ready": False,
                "fast_32gb_ready": False,
            }

    warnings: List[str] = []
    if not deps["cupy"]["available"]:
        warnings.append("cupy not installed (CPU-only mode; GPU 4D-Var execution requires CUDA + cupy)")
    if not deps["eccodes"]["available"]:
        warnings.append(
            "eccodes does not import: radial velocities are dealiased without the HRRR wind background, from the "
            "radar's own wind profile alone (remedy: python -m pip install 'eccodes>=2.37')"
        )
    if not deps["woof.hex"]["available"]:
        warnings.append("woof.hex (WOOF-HEX-A, in recast-woof) does not import in this Python environment")
    if not gpus:
        warnings.append("no NVIDIA GPU detected via nvidia-smi")

    report = {
        "package": "woof-rda",
        "version": __version__,
        "standalone_zero_external_da_framework": True,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "configs_locked_ok": all_configs_ok,
        "configs": config_checks,
        "dependencies": deps,
        "torch_extra": torch_extra,
        "gpus": gpus,
        "sku_assessment": sku_assessment,
        "fp32_env": fp32_env,
        "warnings": warnings,
        "ok": all_configs_ok,
    }

    if strict:
        if not all_configs_ok:
            raise RefusedInputError("DOCTOR STRICT FAILED: frozen config SHA-256 lock verification failed")
        if sku_assessment.get("gpu_missing"):
            raise RefusedInputError(f"REQUESTED GPU NOT FOUND: --gpu {gpu_id} not present in nvidia-smi")
        if engine == "4dvar":
            # Sized from the mesh (woof_rda.vram_need), not a fixed 80 GiB: the tape goes to host memory beyond the
            # budget. With a mesh receipt the mesh must fit; without one the card must hold some mesh.
            free_g = (sku_assessment.get("selected_gpu") or {}).get("free_gib", 0.0)
            if not gpus:
                raise InsufficientVramError("INSUFFICIENT GPU VRAM for the 4dvar engine: no NVIDIA GPU detected")
            mesh_fit = sku_assessment.get("fourdvar_mesh")
            if mesh_fit is not None and not mesh_fit["fits"]:
                raise InsufficientVramError(f"INSUFFICIENT GPU VRAM for the 4dvar engine: {mesh_fit['refusal']}")
            if mesh_fit is None and sku_assessment.get("fourdvar_max_cells_59_levels", 0) <= 0:
                raise InsufficientVramError(
                    f"INSUFFICIENT GPU VRAM for the 4dvar engine: {free_g:.2f} GiB free holds no mesh "
                    f"(the resident need starts at {vram_need.need_gib(0, threads=threads) + vram_need.CARD_MARGIN_GIB:.1f} GiB)"
                )
        elif engine == "fast":
            if not gpus or not sku_assessment.get("fast_32gb_ready"):
                free_g = (sku_assessment.get("selected_gpu") or {}).get("free_gib", 0.0)
                raise InsufficientVramError(
                    f"INSUFFICIENT GPU VRAM for the fast engine: need >= 28.6 GiB free, found {free_g:.2f} GiB"
                )
        if engine in ("4dvar", "fast"):
            for req_dep in ("cupy", "woof.hex"):
                if not deps[req_dep]["available"]:
                    raise MissingDataError(f"MISSING RUNTIME DEPENDENCY for {engine}: {req_dep}")

    return report


def format_doctor_report(report: Dict[str, Any], as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report, indent=2)
    lines = [
        f"WOOF-RDA v{report['version']} Doctor ({report['python']} on {report['platform']})",
        f"  Frozen Config SHA-256 Locks : {'PASS' if report['configs_locked_ok'] else 'FAIL'}",
    ]
    for fn, info in report["configs"].items():
        status = f"OK ({info['sha256'][:12]}...)" if info["ok"] else f"FAIL ({info['error']})"
        lines.append(f"    - {fn}: {status}")
    lines.append("  Core Dependencies:")
    for pkg, info in report["dependencies"].items():
        st = f"OK ({info['version']})" if info["available"] else "MISSING"
        lines.append(f"    - {pkg}: {st}")
    missing = [name for name, version in report["torch_extra"].items() if version is None]
    lines.append(
        "  PyTorch models ([torch] extra, optional): "
        + ("installed" if not missing else f"not installed (missing: {', '.join(missing)})")
    )
    if report["gpus"]:
        lines.append(f"  NVIDIA GPUs ({len(report['gpus'])}):")
        for g in report["gpus"]:
            lines.append(
                f"    - GPU {g['index']}: {g['name']} | {g['free_gib']}/{g['total_gib']} GiB free | sm_{g['compute_cap'].replace('.', '')}"
            )
    else:
        lines.append("  NVIDIA GPUs: none detected (CPU mode)")
    mesh = (report.get("sku_assessment") or {}).get("fourdvar_mesh")
    if mesh:
        lines.append(f"  4D-Var on GPU {report['sku_assessment']['selected_gpu']['index']}, mesh of {mesh['cells']:,} cells x {mesh['levels']} levels: "
                     f"smallest --max-vram-gib {math.ceil(mesh['smallest_budget_gib'] * 10.0 - 1e-6) / 10.0:.1f}")
        lines.append("    " + (f"fits: up to {mesh['budget_gib']:.1f} GiB can be given to it now" if mesh["fits"] else f"DOES NOT FIT: {mesh['refusal']}"))
    if report["warnings"]:
        lines.append("  Notes:")
        for w in report["warnings"]:
            lines.append(f"    * {w}")
    return "\n".join(lines)
