"""One verdict for G0 from the junit files of its legs.

    python tools/battery/g0_summary.py LEG.junit.xml [LEG.junit.xml ...] [--json OUT]

A test is FAILED when any leg failed or errored it, PASSED when some leg passed it and none failed it, and SKIPPED
only when every leg that collected it skipped it.  The skips left are grouped by reason, largest first, so the
next missing export or dependency is the top line.

THE BREAKAGE THIS PREVENTS: with one leg, a test that needs CuPy or torch to import read "skipped" on every gate,
and nothing counted how many (about 94 CuPy and 15 torch tests on 0.7.1's G0).  With two legs and no join, a
skip in one leg hides a pass or a failure in the other.  Exit status: 1 when anything failed, else 0.
"""

from __future__ import annotations

import collections
import json
import re
import sys
import xml.etree.ElementTree as ET


def legs(paths):
    for path in paths:
        for case in ET.parse(path).getroot().iter("testcase"):
            key = f"{case.get('classname')}::{case.get('name')}"
            state, message = "passed", ""
            for child in case:
                if child.tag in ("failure", "error"):
                    state, message = "failed", (child.get("message") or "")
                    break
                if child.tag == "skipped":
                    state, message = "skipped", (child.get("message") or "")
            yield path, key, state, re.sub(r"^Skipped: ", "", message.replace("\n", " "))


def main(argv):
    out = None
    if "--json" in argv:
        i = argv.index("--json")
        out = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    per_leg = collections.defaultdict(collections.Counter)
    seen: dict[str, dict] = {}
    for path, key, state, message in legs(argv):
        per_leg[path][state] += 1
        row = seen.setdefault(key, {"states": set(), "skip": "", "fail": ""})
        row["states"].add(state)
        if state == "skipped":
            row["skip"] = message
        if state == "failed":
            row["fail"] = f"{path}: {message}"
    total = collections.Counter()
    reasons = collections.Counter()
    failed = []
    for key, row in seen.items():
        verdict = ("failed" if "failed" in row["states"] else
                   "passed" if "passed" in row["states"] else "skipped")
        total[verdict] += 1
        if verdict == "skipped":
            reasons[row["skip"][:150]] += 1
        if verdict == "failed":
            failed.append(f"{key} | {row['fail'][:300]}")
    for path, counts in per_leg.items():
        print(f"leg {path}: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
    print(f"G0 joined: {total['passed']} passed, {total['skipped']} skipped, {total['failed']} failed "
          f"({len(seen)} distinct tests)")
    for line in failed:
        print("FAILED", line)
    print("skips left, by reason:")
    for reason, n in reasons.most_common(40):
        print(f"  {n:5d}  {reason}")
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({"legs": {p: dict(c) for p, c in per_leg.items()}, "joined": dict(total),
                       "failed": failed, "skip_reasons": reasons.most_common()}, fh, indent=1)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
