"""store_replay compare: two runs' hash tables (hashes.json) as a byte table, file by file.

  compare.py BEFORE/hashes.json AFTER/hashes.json [--exclude REGEX ...] [--json OUT]

Prints the count of equal, different and missing files by kind (store hour files, tile planes, marks, styles,
products, manifest rows), then every file that is not equal. Exit 0 only when every file is equal (files matching
--exclude are listed apart, by name, and do not count: a named value change such as the 1 km reflectivity fix).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path


def kind(name: str) -> str:
    parts = name.split("/")
    if parts[0] == "store":
        return "store " + ("hour files" if name.endswith(".rws") else parts[-1])
    if "#" in name:
        return "tiles manifest " + name.split("#", 1)[1]
    return "tiles " + (parts[1] if len(parts) > 2 else parts[-1])


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--exclude", action="append", default=[])
    p.add_argument("--only", default=None, help="compare only the files whose name matches this (e.g. /003)")
    p.add_argument("--json", default=None)
    a = p.parse_args(argv)
    before = json.loads(Path(a.before).read_text())["files"]
    after = json.loads(Path(a.after).read_text())["files"]
    if a.only:
        only = re.compile(a.only)
        before = {k: v for k, v in before.items() if only.search(k)}
        after = {k: v for k, v in after.items() if only.search(k)}
    excluded = [re.compile(x) for x in a.exclude]
    table: dict[str, Counter] = {}
    odd: list[tuple[str, str]] = []
    named: list[tuple[str, str]] = []
    for name in sorted(set(before) | set(after)):
        state = ("equal" if before.get(name) == after.get(name) else
                 "missing after" if name not in after else "missing before" if name not in before else "different")
        if state != "equal" and any(x.search(name) for x in excluded):
            named.append((state, name))
            continue
        table.setdefault(kind(name), Counter())[state] += 1
        if state != "equal":
            odd.append((state, name))
    print(f"{'kind':34s} {'equal':>7s} {'different':>9s} {'missing before':>14s} {'missing after':>13s}")
    for k in sorted(table):
        c = table[k]
        print(f"{k:34s} {c['equal']:7d} {c['different']:9d} {c['missing before']:14d} {c['missing after']:13d}")
    total = sum(sum(c.values()) for c in table.values())
    equal = sum(c["equal"] for c in table.values())
    print(f"TOTAL {equal} of {total} equal; {len(odd)} not equal; {len(named)} excluded by name")
    for state, name in odd[:200]:
        print(f"  {state:14s} {name}")
    for state, name in named:
        print(f"  excluded ({state}) {name}")
    if a.json:
        Path(a.json).write_text(json.dumps({"equal": equal, "total": total, "not_equal": odd, "excluded": named,
                                            "by_kind": {k: dict(c) for k, c in table.items()}}, indent=1))
    return 0 if not odd else 1


if __name__ == "__main__":
    sys.exit(main())
