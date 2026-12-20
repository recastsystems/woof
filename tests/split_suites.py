"""Exercise prepared single domains and trees for a complete profile list.

Supply a JSON array of profile names and one go --prepare-only receipt per
profile and layout. Each experiment needs an intermediate checkpoint and
one frame per history file. For example, from the checkout with PYTHONPATH=.

    python tests/split_suites.py --profiles profiles.json --out checks \
        --lease 'pool-command {cards}' cases/*/*/prepare-only.json

By default each case runs strict and fast, with 2, 4 and 8 repeated IDs,
all domains, nests only and parent only (where applicable), uninterrupted
and with a restart in each direction. Give --ids 0 1 2 3 --splits 2 3 4
for distinct cards. Use --plan to validate the coverage before launching.
The matrix keeps forecasts for inspection. Budget storage per case or use
one profile at a time with a one-entry list. See split_equals_whole.py
for the numeric contract and the CPU-only comparison command.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import tomllib

from split_equals_whole import matrix, variants


@dataclass(frozen=True)
class Case:
    root: Path
    experiment_config: Path
    wps_namelist: Path | None
    grids: tuple[int, ...]


def prepared_case(path):
    from woof.experiment import load_experiment
    from woof.physics_compat import identify_single_domain_profile

    receipt = json.loads(path.read_text())
    if receipt["schema"] != "gpuwm-go-prepare-only-v1":
        raise ValueError(f"Unknown preparation receipt {path}")
    root = Path(receipt["prepared_root"]).resolve(strict=True)
    config = Path(receipt["experiment_config"]).resolve(strict=True)
    data = tomllib.loads(config.read_text())
    exp = data["experiment"]
    if not 0 < exp.get("restart_interval_s", 0) < exp["run_seconds"]:
        raise ValueError(f"Expected an intermediate restart_interval_s in {config}")
    if "devices" in data:
        raise ValueError(f"Prepare without [devices] for an unsplit reference in {config}")
    profile = identify_single_domain_profile(load_experiment(config).root.run)
    if not root.is_dir() or not profile:
        raise ValueError(f"Unknown profile or missing input directory for {path}")
    grids = tuple(g["grid_id"] for g in data["domain"])
    layout = "tree" if len(grids) > 1 else "single"
    wps = receipt.get("wps_namelist")
    if layout == "single" and not wps:
        raise ValueError(f"Missing WPS namelist in {path}")
    return profile, layout, Case(root, config, Path(wps).resolve(strict=True) if wps else None, grids)


def suite_plan(profiles, cases, layouts=("single", "tree")):
    from woof.physics_registry import TEMPLATE_ID_ALIASES

    if not isinstance(profiles, list) or not profiles or not all(
            isinstance(name, str) and name for name in profiles):
        raise ValueError("Expected a nonempty JSON array of profile names")
    names = [TEMPLATE_ID_ALIASES.get(p, p) for p in profiles]
    if len(set(names)) != len(names) or len(set(layouts)) != len(layouts):
        raise ValueError("Repeated profile or layout")
    need = [(name, layout) for name in names for layout in layouts]
    ready = {}
    for name, layout, case in cases:
        key = (name, layout)
        if key in ready or key not in need:
            raise ValueError(f"Repeated or unexpected case {name}/{layout}")
        ready[key] = case
    missing = [f"{p}/{l}" for p, l in need if (p, l) not in ready]
    if missing:
        raise ValueError("Profile list missing " + ", ".join(missing))
    return [(p, l, ready[p, l]) for p, l in need]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", action="store_true", help="validate inputs without running forecasts")
    parser.add_argument("--layouts", choices=["single", "tree"], nargs="+", default=["single", "tree"])
    parser.add_argument("--modes", choices=["strict", "fast"], nargs="+", default=["strict", "fast"])
    parser.add_argument("--splits", type=int, choices=[2, 3, 4, 8], nargs="+", default=[2, 4, 8])
    parser.add_argument("--ids", type=int, nargs="+", default=[0])
    parser.add_argument("--lease", help="pool command without the final --")
    parser.add_argument("--no-memory-gate", action="store_true", help="only for known-fit repeated IDs")
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    if min(args.ids) < 0 or any(len(set(x)) != len(x) for x in (args.modes, args.splits)):
        parser.error("Invalid card ID, repeated mode or repeated split width")
    plan = suite_plan(json.loads(args.profiles.read_text()),
                      map(prepared_case, args.receipts), args.layouts)
    jobs = []
    for index, (name, layout, case) in enumerate(plan):
        count = len(list(variants(args.ids, case.grids, args.splits)))
        out = args.out / f"{index:03d}-{layout}"
        print(name, layout, out, len(args.modes) * (1 + 3 * count), "forecasts", flush=True)
        jobs.append((name, layout, argparse.Namespace(**{
            **vars(args), **vars(case), "out": out, "no_restart": False})))
    if args.plan:
        return True
    args.out.mkdir(parents=True, exist_ok=False)
    passed = True
    with (args.out / "summary.jsonl").open("x") as stream:
        for name, layout, job in jobs:
            ok = matrix(job)
            passed &= ok
            print(json.dumps({"profile": name, "layout": layout, "directory": job.out.name,
                              "modes": job.modes, "splits": job.splits, "ids": job.ids,
                              "passed": ok}), file=stream, flush=True)
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
