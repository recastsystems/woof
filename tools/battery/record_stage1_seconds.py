"""Re-record tools/battery/stage1_file_seconds.json from the JUnit files of one Stage 1 leg.

    python tools/battery/record_stage1_seconds.py --note "WHERE AND HOW IT RAN" STAGE1.xml [STAGE1-by-test.xml ...]

Each selected file's weight is the sum of its tests' ``time`` attributes over the given JUnit files (the by-file,
by-test and serial passes of one leg). ``run_stage1.py --shard`` deals the files by these weights; a file the
record does not name counts as the median, so a new test file needs no entry and a stale record only unbalances
the shards, never drops a file. Record from a leg on the shape the public cpu job runs (4 CPUs, 4 workers).
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import xml.etree.ElementTree as ElementTree

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools.battery import run_stage1  # noqa: E402


def file_of(classname: str, files: set[str]) -> str | None:
    """The selected file a JUnit ``classname`` (``tests.test_x`` or ``tests.test_x.TestY``) belongs to."""
    parts = classname.split(".")
    for end in range(len(parts), 0, -1):
        candidate = "/".join(parts[:end]) + ".py"
        if candidate in files:
            return candidate
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("junit", nargs="+", type=pathlib.Path)
    parser.add_argument("--note", required=True, help="where and how the leg ran")
    parser.add_argument("--root", type=pathlib.Path, default=run_stage1.ROOT)
    args = parser.parse_args(argv)
    files = set(run_stage1.selected_files(args.root, platform="linux"))
    seconds: collections.Counter[str] = collections.Counter()
    unplaced = 0
    for path in args.junit:
        for case in ElementTree.parse(path).getroot().iter("testcase"):
            name = file_of(case.get("classname") or "", files)
            if name is None:
                unplaced += 1
                continue
            seconds[name] += float(case.get("time") or 0.0)
    record = {"note": args.note, "files": len(seconds), "total_seconds": round(sum(seconds.values()), 1),
              "seconds": {name: round(value, 2) for name, value in sorted(seconds.items())}}
    (args.root / run_stage1.SECONDS).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"{run_stage1.SECONDS}: {len(seconds)} files, {record['total_seconds']:.0f} s; "
          f"{unplaced} test cases matched no selected file")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
