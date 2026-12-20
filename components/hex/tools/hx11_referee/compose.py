"""Compose one HX11 verdict per release from several run folders (run.sh outputs).

usage: compose.py OUT.json BASE [GROUP ...]
  BASE    the pass over every listed file (run.sh, all grants)
  GROUP   LABEL=DIR[@FILE+FILE...]   a later run whose outcome for a test id replaces the earlier one; with @, only
                                     those test files are taken from DIR (e.g. the files a fix run touched)
          LABEL*=DIR,DIR,...         a fixture-set group: every DIR is one fixture set, each test id counts once per
                                     set (keyed SET::id), and the earlier outcomes for those ids are dropped
Writes totals, per-family-label counts, and every failure/error with its message.
"""
import collections
import glob
import json
import os
import sys
import xml.etree.ElementTree as ET


def outcomes(folder, files=None):
    res = {}
    for path in sorted(glob.glob(os.path.join(folder, "junit", "*.xml"))):
        name = os.path.basename(path)[:-4]                      # tests_test_x.py
        if files and not any(name == "tests_" + f.replace("/", "_") or name.endswith(f.replace("/", "_"))
                              for f in files):
            continue
        for case in ET.parse(path).getroot().iter("testcase"):
            tid = f"{case.get('classname')}::{case.get('name')}"
            state, msg = "passed", ""
            for kind in ("skipped", "failure", "error"):
                el = case.find(kind)
                if el is not None:
                    state, msg = kind, (el.get("message") or "").replace("\n", " ")[:300]
            res[tid] = (state, msg, os.path.basename(os.path.normpath(folder)))
    return res


def main():
    out, base, groups = sys.argv[1], sys.argv[2], sys.argv[3:]
    final = {tid: v + ("base",) for tid, v in outcomes(base).items()}
    for g in groups:
        label, spec = g.split("=", 1)
        if label.endswith("*"):
            label = label[:-1]
            sets = {os.path.basename(os.path.normpath(d)): outcomes(d) for d in spec.split(",")}
            ids = {tid for s in sets.values() for tid in s}
            for tid in ids:
                final.pop(tid, None)
            for sname, s in sets.items():
                for tid, v in s.items():
                    final[f"{sname}::{tid}"] = v + (label,)
        else:
            d, _, files = spec.partition("@")
            for tid, v in outcomes(d, files.split("+") if files else None).items():
                final[tid] = v + (label,)
    totals = collections.Counter(v[0] for v in final.values())
    by_label = collections.defaultdict(collections.Counter)
    for v in final.values():
        by_label[v[3]][v[0]] += 1
    json.dump({"totals": dict(totals), "cases": len(final),
               "by_source": {k: dict(c) for k, c in sorted(by_label.items())},
               "failed": {t: [v[0], v[2], v[1]] for t, v in sorted(final.items()) if v[0] in ("failure", "error")},
               "skip_reasons": dict(collections.Counter(v[1][:120] for v in final.values() if v[0] == "skipped").most_common())},
              open(out, "w"), indent=1)
    print(json.dumps({"totals": dict(totals), "cases": len(final)}))


if __name__ == "__main__":
    main()
