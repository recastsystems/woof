"""Diff two field-set tables record by record (one record = one field at one level).

usage: python -I diff_field_set.py PRESENT.json REGENERATED.json OUT.tsv
Identity: discipline.category.number, level type, level value, second level type and value,
template, statistic. Prints counts; writes one line per present record and per regenerated-only
record.
"""
import json
import sys


def recs(doc, files=None):
    out = {}
    for f in doc["fields"]:
        if files and f["file"] not in files:
            continue
        lt2 = f.get("level2_type")
        lt2 = None if lt2 in (None, 255) else lt2
        # a surface without a value (surface, cloud base, entire atmosphere ...) is written as 0
        levels = f["levels"] or [0.0]
        l2s = f.get("levels2") or []
        for li, lv in enumerate(levels):
            # the writer's rule: one second surface per level when the lists match, else the first, else 0
            l2 = (l2s[li] if len(l2s) == len(levels) else (l2s[0] if l2s else 0.0)) if lt2 is not None else None
            k = (f"{f['discipline']}.{f['category']}.{f['number']}", f["level_type"], lv, lt2, l2, f["template"], f["stat"])
            out.setdefault(k, f)
    return out


def main():
    present = json.load(open(sys.argv[1]))
    regen = json.load(open(sys.argv[2]))
    p = recs(present)
    r = recs(regen)
    # loose identity: parameter and level type only, to tell "level set differs" from "absent"
    loose_r = {(k[0], k[1], k[3], k[5], k[6]) for k in r}
    lines = []
    counts = {"present": len(p), "regenerated": len(r), "same_identity": 0, "same_identity_window_differs": 0,
              "same_parameter_other_level": 0, "present_only": 0, "regenerated_only": 0}
    for k, f in p.items():
        if k in r:
            g = r[k]
            w = "same" if (f.get("window") == g.get("window")) else f"window {f.get('window')} / {g.get('window')}"
            counts["same_identity"] += 1
            if w != "same":
                counts["same_identity_window_differs"] += 1
            lines.append(("in-ncep", f["file"], f["shortname"], *map(str, k), g["file"], str(g.get("decimal_scale")), str(g.get("binary_scale")), w))
        elif (k[0], k[1], k[3], k[5], k[6]) in loose_r:
            counts["same_parameter_other_level"] += 1
            lines.append(("ncep-other-levels", f["file"], f["shortname"], *map(str, k), "", "", "", ""))
        else:
            counts["present_only"] += 1
            lines.append(("present-only", f["file"], f["shortname"], *map(str, k), "", "", "", ""))
    for k, g in r.items():
        if k not in p:
            counts["regenerated_only"] += 1
            lines.append(("ncep-only", g["file"], g["shortname"], *map(str, k), g["file"], str(g.get("decimal_scale")), str(g.get("binary_scale")), ""))
    with open(sys.argv[3], "w", newline="\n") as o:
        o.write("status\tfile\tname\tdcn\tlevel_type\tlevel\tlevel2_type\tlevels2\ttemplate\tstat\tncep_file\tD\tE\twindow\n")
        for l in lines:
            o.write("\t".join(l) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
