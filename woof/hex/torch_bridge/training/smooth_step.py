"""Propose and score a surface-flux update from native station gradients at a common center.

Each date contributes one joint station loss. Reuse that center's decision tape for
the smooth line search. Run the ordinary forecast at each accepted weight vector.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def per_date(paths, expected):
    rows = [json.loads(p.read_text()) for p in paths]
    by_date = {r["cycle"]: r for r in rows}
    if len(by_date) != len(rows) or set(by_date) != set(expected):
        raise ValueError("one receipt for each listed training date is required")
    return by_date


def proposal(rows, radius, scale, captures=None):
    if not 0 < scale <= 1 or not math.isfinite(radius) or radius <= 0:
        raise ValueError("the weight radius must be positive and the backtracking scale in (0, 1]")
    first = next(iter(rows.values()))["weights"]
    for row in rows.values():
        if (row["weights"] != first or row.get("station_mask_sha256") is not None or
                row["replay_equal"] <= 0 or row["replay_diff"] != 0):
            raise ValueError("the daily adjoints must use the full station loss at one checked center")
    grad = np.mean([r["gradient"] for r in rows.values()], axis=0, dtype=np.float64)
    if grad.shape != (2,) or not np.isfinite(grad).all() or not np.any(grad):
        raise ValueError("the mean native gradient must be a finite, nonzero two-vector")
    center = np.asarray(first, dtype=np.float32)
    candidate = np.asarray(center - (scale * radius / np.max(np.abs(grad))) * grad, dtype=np.float32)
    predicted = float(grad @ (candidate.astype(np.float64) - center))
    if not np.isfinite(predicted) or predicted >= 0:
        raise ValueError("the proposed finite-precision update is not a descent direction")
    cases = {d: {k: r[k] for k in ("loss", "plan_sha256", "init_sha256", "t_count", "td_count")}
             for d, r in rows.items()}
    if captures is not None:
        if set(captures) != set(rows):
            raise ValueError("capture dates differ from gradient dates")
        for date, case in cases.items():
            saved = captures[date]
            manifest = saved.get("manifest_sha256")
            if (saved["mode"] != "capture" or saved["weights"] != first or not manifest or
                    any(saved[k] != case[k] for k in ("init_sha256", "t_count", "td_count")) or
                    not math.isclose(saved["loss"], case["loss"], abs_tol=1e-10, rel_tol=0)):
                raise ValueError(f"{date} capture differs from the native center")
            native = rows[date]
            if native.get("training_cloud_onset_sha256") not in (None, manifest):
                raise ValueError(f"{date} adjoint used a different cloud-onset tape")
            if native.get("station_rows_sha256") not in (None, saved.get("station_rows_sha256")):
                raise ValueError(f"{date} capture used other station observations")
            case["manifest_sha256"] = manifest
            if saved.get("station_rows_sha256"):
                case["station_rows_sha256"] = saved["station_rows_sha256"]
    return dict(schema="surface-bowen-step/v1", old_weights=center.tolist(), weights=candidate.tolist(),
                radius=radius, scale=scale, gradient=grad.tolist(), predicted_change=predicted,
                base_loss=float(np.mean([r["loss"] for r in rows.values()])),
                dates=cases)


def score(proposed, rows, mode):
    losses = []
    for date, base in proposed["dates"].items():
        row = rows[date]
        if (row["weights"] != proposed["weights"] or row["mode"] != mode or
                any(row[k] != base[k] for k in ("init_sha256", "t_count", "td_count"))):
            raise ValueError(f"{date} used different weights, mode, initial data or station support")
        if base.get("station_rows_sha256") and row.get("station_rows_sha256") != base["station_rows_sha256"]:
            raise ValueError(f"{date} used other station observations")
        if mode == "replay" and (not base.get("manifest_sha256") or
                                 row.get("manifest_sha256") != base["manifest_sha256"]):
            raise ValueError(f"{date} must replay the decision tape captured at the native center")
        if not math.isfinite(row["loss"]):
            raise ValueError(f"{date} has a nonfinite station loss")
        losses.append(row["loss"])
    return float(np.mean(losses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prop = sub.add_parser("propose")
    prop.add_argument("--split", type=Path, required=True)
    prop.add_argument("--gradients", type=Path, nargs="+", required=True)
    prop.add_argument("--captures", type=Path, nargs="+", required=True,
                      help="Daily scored capture receipts at the same weights as the adjoints")
    prop.add_argument("--radius", type=float, default=.025)
    prop.add_argument("--scale", type=float, default=1.)
    grade = sub.add_parser("score")
    grade.add_argument("--proposal", type=Path, required=True)
    grade.add_argument("--smooth", type=Path, nargs="+", required=True)
    grade.add_argument("--ordinary", type=Path, nargs="+")
    for command in (prop, grade):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "propose":
        dates = json.loads(args.split.read_text())["train_days"]
        report = proposal(per_date(args.gradients, dates), args.radius, args.scale,
                          per_date(args.captures, dates))
    else:
        report = json.loads(args.proposal.read_text())
        by_date = per_date(args.smooth, report["dates"])
        loss = score(report, by_date, "replay")
        limit = report["base_loss"] + 1e-4 * report["predicted_change"]
        report.update(smooth_loss=loss, smooth_by_date={d: r["loss"] for d, r in by_date.items()},
                      accepted=loss <= limit, armijo_limit=limit)
        if args.ordinary:
            ordinary = per_date(args.ordinary, report["dates"])
            report["ordinary_loss"] = score(report, ordinary, "ordinary")
            report["ordinary_by_date"] = {d: r["loss"] for d, r in ordinary.items()}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
