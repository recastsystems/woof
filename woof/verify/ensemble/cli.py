"""woof verify-ensemble --members LIST.json --baselines BASE.json --obs OBS.json --out DIR"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def add_arguments(parser):
    parser.add_argument("--members", type=Path, required=True, help="LIST.json: the ensemble's members (any engine, any run)")
    parser.add_argument("--baselines", type=Path, help="BASE.json: HRRR, RRFS, the REFS recipe or the archived HREF members beside it")
    parser.add_argument("--obs", type=Path, required=True, help="OBS.json: ASOS, soundings, buoys, MRMS, GLM")
    parser.add_argument("--out", type=Path, required=True, help="writes scores.json, CSV tables and charts/")
    parser.add_argument("--keep-fields", action="store_true", help="keep the members' fields on the lattice (work/fields)")
    return parser


def _run(args) -> int:
    from .core import run
    read = lambda path: json.loads(path.read_text(encoding="utf-8"))  # noqa: E731
    try:
        doc = run(read(args.members), read(args.baselines) if args.baselines else {}, read(args.obs), args.out,
                  keep_fields=args.keep_fields, log=lambda s: print(s, file=sys.stderr, flush=True))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"woof verify-ensemble: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"scores": str(args.out / "scores.json"), "groups": list(doc["groups"]),
                      "seconds": doc["seconds"]}))
    return 0


def register_cli(subparsers):
    parser = subparsers.add_parser("verify-ensemble", help="EXPERIMENTAL: score an ensemble and its baselines against stations, soundings, "
                                        "buoys, radar and lightning")
    add_arguments(parser)
    parser.set_defaults(func=_run)


def main(argv=None):
    return _run(add_arguments(argparse.ArgumentParser(description=__doc__)).parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
