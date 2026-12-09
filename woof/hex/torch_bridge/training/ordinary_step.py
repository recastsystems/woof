"""Propose a surface-flux update and judge it with ordinary station forecasts."""
import argparse
import json
from pathlib import Path

from .smooth_step import per_date, proposal, score


def propose(rows, radius, halvings, center_forecasts):
    if halvings not in range(4):
        raise ValueError("use the initial proposal or one of three successive halvings")
    candidate = proposal(rows, radius, 0.5 ** halvings)
    candidate["halvings"] = halvings
    for date, row in rows.items():
        if row.get("station_rows_sha256"):
            candidate["dates"][date]["station_rows_sha256"] = row["station_rows_sha256"]
    if set(center_forecasts) != set(rows):
        raise ValueError("the ordinary center must cover each training date")
    center = dict(candidate, weights=candidate["old_weights"])
    candidate["native_base_loss"] = candidate["base_loss"]
    candidate["base_loss"] = score(center, center_forecasts, "ordinary")
    return candidate


def judge(candidate, forecasts):
    if set(candidate["dates"]) != set(forecasts):
        raise ValueError("the ordinary forecasts must cover the training dates exactly")
    loss = score(candidate, forecasts, "ordinary")
    accepted = loss < candidate["base_loss"]
    return dict(candidate, ordinary_loss=loss, change=loss-candidate["base_loss"], accepted=accepted,
                stop=not accepted and candidate["halvings"]==3,
                ordinary_by_date={d:r["loss"] for d,r in forecasts.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    make = sub.add_parser("propose")
    make.add_argument("--split", type=Path, required=True)
    make.add_argument("--gradients", type=Path, nargs="+", required=True)
    make.add_argument("--center-ordinary", type=Path, nargs="+", required=True)
    make.add_argument("--radius", type=float, required=True)
    make.add_argument("--halvings", type=int, default=0)
    decide = sub.add_parser("judge")
    decide.add_argument("--proposal", type=Path, required=True)
    decide.add_argument("--ordinary", nargs="+", type=Path, required=True)
    for cmd in [make,decide]:
        cmd.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.operation == "propose":
        days=json.loads(args.split.read_text())["train_days"]
        result=propose(per_date(args.gradients,days),args.radius,args.halvings,
                       per_date(args.center_ordinary,days))
    else:
        trial=json.loads(args.proposal.read_text())
        result=judge(trial,per_date(args.ordinary,trial["dates"]))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
