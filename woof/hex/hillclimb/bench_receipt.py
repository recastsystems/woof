# SPDX-License-Identifier: Apache-2.0
"""Receipts of the hillclimb benchmark: what ran, on what, from which inputs, with which outputs and scores.

A receipt is JSON (``gpuwm-hex.hillclimb.receipt/1``). ``receipt_sha256`` is the sha256 of the receipt's canonical
JSON without that key, so any edit to a posted receipt shows. Signing is not done yet; the hashes are mandatory.
"""

from __future__ import annotations

import functools
import importlib
import importlib.metadata as _md
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

from .bench_common import canonical_json, sha256_text, tree_digest, utc_now

SCHEMA = "gpuwm-hex.hillclimb.receipt/1"


@functools.lru_cache(maxsize=1)
def packages() -> dict[str, Any]:
    """Installed versions, and the sha256 of the hexcore and woof trees actually imported (an overlay or a stale
    install shows as a different tree digest under the same version string)."""

    out: dict[str, Any] = {"python": platform.python_version()}
    for dist in ("recast-woof", "gpuwm-kernels", "gpuwm-kernels-startup", "cupy-cuda12x", "cupy-cuda13x",
                 "numpy", "netCDF4"):
        try:
            out[dist] = _md.version(dist)
        except _md.PackageNotFoundError:
            pass
    # (WOOF) the names bench, compare and trials read; under any other name both sides are absent and read as equal
    for mod, name in (("woof.hex", "hexcore"), ("woof", "gpuwm")):
        try:
            m = importlib.import_module(mod)
            root = Path(m.__file__).resolve().parent
            out[f"{name}_tree"] = {"path_name": root.name, **tree_digest(root)}
            if mod == "woof.hex":
                # the forecast engine without the benchmark's own code: what decides a forecast's bytes
                out["hexcore_engine_tree"] = tree_digest(root, exclude_parts=("hillclimb",))
        except ImportError:
            pass
    return out


def card() -> dict[str, Any]:
    """The card class the forecasts ran on (name, compute capability, memory, driver), from nvidia-smi."""

    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        rows = [r.strip() for r in q.stdout.splitlines() if r.strip()]
    except (OSError, subprocess.SubprocessError):
        rows = []
    if not rows:
        return {"class": "none", "count": 0}
    name, cc, mem, drv = [x.strip() for x in rows[0].split(",")]
    return {"class": name, "compute_capability": cc, "memory": mem, "driver": drv, "count_visible": len(rows)}


def seal(receipt: dict) -> dict:
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    receipt = dict(body)
    receipt["receipt_sha256"] = sha256_text(canonical_json(body))
    return receipt


def check_seal(receipt: dict) -> bool:
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    return receipt.get("receipt_sha256") == sha256_text(canonical_json(body))


def build(*, recipe: dict, recipe_id: str, bench: str, cases_sha256: str, split: str, case_ids: list[str],
          manifest_sha256: str | None, per_case: dict, scores: dict, recipe_rules: dict, card_info: dict,
          final: bool = False, extra: dict | None = None, packages_used: dict | None = None) -> dict:
    r = {
        "schema": SCHEMA,
        "created_utc": utc_now(),
        "bench": bench,
        "recipe": recipe,
        "recipe_id": recipe_id,
        "cases_sha256": cases_sha256,
        "split": split,
        "case_ids": case_ids,
        "final": bool(final),
        "input_manifest_sha256": manifest_sha256,
        "packages": packages_used or packages(),
        "card": card_info,
        "per_case": per_case,
        "scorer_version": scores.get("scorer"),
        "scores": scores,
        "recipe_rules": recipe_rules,
    }
    if extra:
        r.update(extra)
    return seal(r)


def load(path: Path) -> dict:
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    if r.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a hillclimb receipt (schema {r.get('schema')!r})")
    return r
