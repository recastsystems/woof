"""Summarize an HX11 run folder: totals, skip reasons, and each failure, from the per-file JUnit files.

usage: summarize.py OUT [OUT_B]   With OUT_B, also lists each test id whose outcome differs between the two runs.
"""
import collections
import glob
import json
import os
import re
import sys
import xml.etree.ElementTree as ET


def outcomes(folder):
    res = {}
    for path in sorted(glob.glob(os.path.join(folder, "junit", "*.xml"))):
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            res[os.path.basename(path)[:-4] + "::<junit unreadable>"] = ("error", "unreadable junit")
            continue
        for case in root.iter("testcase"):
            tid = f"{case.get('classname')}::{case.get('name')}"
            state, msg = "passed", ""
            for kind in ("skipped", "failure", "error"):
                el = case.find(kind)
                if el is not None:
                    state, msg = kind, (el.get("message") or "").replace("\n", " ")
            res[tid] = (state, msg)
    return res


def reason(msg):
    msg = re.sub(r"^.*?\.py:\d+: ", "", msg)
    msg = re.sub(r"(/[^\s'\"]+)+", "<path>", msg)
    return msg[:160]


def main():
    a = outcomes(sys.argv[1])
    out = {"folder": os.path.basename(os.path.abspath(sys.argv[1])),
           "totals": dict(collections.Counter(s for s, _ in a.values())),
           "files": len(glob.glob(os.path.join(sys.argv[1], "junit", "*.xml"))),
           "skip_reasons": dict(collections.Counter(reason(m) for s, m in a.values() if s == "skipped").most_common()),
           "failed": {t: m[:300] for t, (s, m) in sorted(a.items()) if s in ("failure", "error")}}
    if len(sys.argv) > 2:
        b = outcomes(sys.argv[2])
        out["compared_with"] = os.path.basename(os.path.abspath(sys.argv[2]))
        out["differs"] = {t: [a.get(t, ("absent", ""))[0], b.get(t, ("absent", ""))[0]]
                          for t in sorted(set(a) | set(b)) if a.get(t, ("absent",))[0] != b.get(t, ("absent",))[0]}
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
