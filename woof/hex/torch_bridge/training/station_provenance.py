"""Identify the recorded forecast and the matched observations used by a station gradient."""

import hashlib
import math

import numpy as np


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def station_context(plan, record, init, rows, mask_sha):
    init_sha = file_sha256(init)
    if init_sha != record["init_sha256"]:
        raise ValueError("initial conditions differ from the recorded forecast")
    # The loss consumes these three columns in this order. Hash the actual
    # matched, elevation-corrected observations, independent of JSON formatting.
    row_bytes = np.asarray(rows, dtype="<f8", order="C").tobytes()
    return {
        "plan_sha256": file_sha256(plan / "plan.json"),
        "init_sha256": init_sha,
        "cycle": record["limited_area_case"]["start_time"][:13].replace("_", "T"),
        "station_mask_sha256": mask_sha,
        "station_rows_sha256": hashlib.sha256(row_bytes).hexdigest(),
        "t_count": len(rows),
        "td_count": int(np.isfinite(rows[:, 2]).sum()),
    }


def validate_station_reverse(native, context, baseline_loss):
    """Validate a zero-centered two-parameter reverse before any signed forecast."""
    if native.get("weights") != [0.0, 0.0]:
        raise ValueError("the direction check requires a reverse computed at two zero weights")
    for name in ("plan_sha256", "init_sha256", "cycle", "t_count", "td_count"):
        if native.get(name) != context[name]:
            raise ValueError(f"the station reverse differs from the direction check in {name}")
    # The original unmasked receipts predate the station-mask field.
    if native.get("station_mask_sha256") != context["station_mask_sha256"]:
        raise ValueError("the reverse and finite differences use different station-cell masks")
    if "station_rows_sha256" in native and native["station_rows_sha256"] != context["station_rows_sha256"]:
        raise ValueError("the reverse and finite differences use different matched station rows")
    loss = native.get("loss")
    # CPU and GPU reduce the same FP64 Huber objective in different orders.
    if not isinstance(loss, (int, float)) or not math.isfinite(loss) or not math.isclose(
        loss, baseline_loss, rel_tol=1e-12, abs_tol=1e-12
    ):
        raise ValueError("the reverse and recorded forecast differ in baseline station loss")
    gradient = np.asarray(native.get("gradient"), dtype=float)
    if gradient.shape != (2,) or not np.isfinite(gradient).all():
        raise ValueError("the station reverse must supply two finite gradient components")
    return gradient
