"""Build an RRFS field-set table (the schema of rrfs_mpas_postcntrl_L60.json) from NCEP's own
RRFS output: the wgrib2 inventories (.idx) of the prslev, natlev and testbed files and, for each
record, sections 4 and 5 of the GRIB2 file as ecCodes decodes them.

What each column comes from:
  file, order            which NCEP file carries the record, and the record's place in it (.idx)
  discipline, category,  section 0 and section 4 (WMO-No. 306 code tables 0.0, 4.1, 4.2; entries
  number, ncep_local     of 192 and above are NCEP local, per NCEP's GRIB2 documentation)
  level_type, levels,    section 4 fixed surfaces (code table 4.5), value / 10^scale factor, in
  level2_type, levels2   the order NCEP's file lists them
  level_scale,           the scale factors NCEP writes the fixed surfaces with
  level2_scale
  template, stat         product definition template (4.0 or 4.8) and statistical process
                         (code table 4.10)
  window                 from the time ranges of every inventory given: `null` when each window
                         starts at the initial time; `last:Nh` when each is the last N hours
  decimal_scale,         section 5 decimal and binary scale factors NCEP packs the record with (the
  binary_scale           most common value over the field's levels and the files given)
  shortname              the writer's name for the record: looked up by identity in KEYS (a
                         two-column table, identity -> name); a record without a name is written
                         as "ncep:<wgrib2 name>:<level>" and the writer leaves it out by name

usage: python -I gen_rrfs_field_set.py --keys rrfs_field_keys.tsv --out OUT.json
           (--file KIND IDX GRIB2)... [--idx KIND IDX]...
  --file  an inventory and its GRIB2 file (sections 4 and 5 are read from the file)
  --idx   an inventory of another forecast hour (windows only)
KIND is prslev, natlev or testbed (RRFS v2), or 2dfld (NCEP's operational RRFS single-level file).
"""
import argparse
import collections
import json
import re
import subprocess

KEYS = [
    "discipline", "parameterCategory", "parameterNumber", "productDefinitionTemplateNumber",
    "typeOfFirstFixedSurface", "scaleFactorOfFirstFixedSurface", "scaledValueOfFirstFixedSurface",
    "typeOfSecondFixedSurface", "scaleFactorOfSecondFixedSurface", "scaledValueOfSecondFixedSurface",
    "typeOfStatisticalProcessing", "lengthOfTimeRange", "forecastTime", "indicatorOfUnitForTimeRange",
    "decimalScaleFactor", "binaryScaleFactor", "aerosolType",
]
DATSET = {"prslev": "POSTPRS", "natlev": "POSTNAT", "testbed": "POSTTWO", "2dfld": "POSTTWO"}
WINDOW = re.compile(r"(\d+)-(\d+) (hour|min|day)")


def read_idx(path):
    rows = []
    for line in open(path):
        f = line.rstrip("\n").split(":")
        if len(f) >= 6:
            rows.append({"n": f[0], "name": f[3], "level": f[4], "time": f[5]})
    return rows


def as_int(x):
    try:
        return int(x)
    except ValueError:
        return None


def read_sections(path):
    p = ",".join(f"{k}:i" for k in KEYS)
    out = subprocess.run(["grib_get", "-f", "-p", p, path], capture_output=True, text=True, check=True).stdout
    return [dict(zip(KEYS, (as_int(v) for v in line.split()))) for line in out.splitlines()]


def surface(t, s, v):
    if t is None or t == 255:
        return None, None, None
    if s is None or v is None:
        return t, None, None
    return t, float(v) / 10 ** s, s


def identity(r):
    return (r["discipline"], r["parameterCategory"], r["parameterNumber"], r["template"],
            r["level_type"], r["level2_type"], r["stat"], r["aerosol"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", nargs=3, action="append", default=[], metavar=("KIND", "IDX", "GRIB2"))
    ap.add_argument("--idx", nargs=2, action="append", default=[], metavar=("KIND", "IDX"))
    ap.add_argument("--keys", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    names = {}
    for line in open(a.keys):
        if line.strip() and not line.startswith("#"):
            k, v = line.rstrip("\n").split("\t")[:2]
            names[k] = v

    records = []
    for fi, (kind, idx, grib) in enumerate(a.file):
        inv, sec = read_idx(idx), read_sections(grib)
        if len(inv) != len(sec):
            raise SystemExit(f"{idx}: {len(inv)} inventory lines but {len(sec)} records in {grib}")
        for order, (i, s) in enumerate(zip(inv, sec)):
            t1, v1, s1 = surface(s["typeOfFirstFixedSurface"], s["scaleFactorOfFirstFixedSurface"], s["scaledValueOfFirstFixedSurface"])
            t2, v2, s2 = surface(s["typeOfSecondFixedSurface"], s["scaleFactorOfSecondFixedSurface"], s["scaledValueOfSecondFixedSurface"])
            records.append({
                "file": kind, "file_index": fi, "order": order, "wgrib2": i["name"], "wgrib2_level": i["level"],
                "discipline": s["discipline"], "parameterCategory": s["parameterCategory"],
                "parameterNumber": s["parameterNumber"], "template": s["productDefinitionTemplateNumber"],
                "level_type": t1, "level": v1, "level_scale": s1, "level2_type": t2, "level2": v2, "level2_scale": s2,
                "stat": s["typeOfStatisticalProcessing"] if s["productDefinitionTemplateNumber"] == 8 else None,
                "aerosol": s["aerosolType"], "D": s["decimalScaleFactor"], "E": s["binaryScaleFactor"],
            })

    # windows from every inventory given: name + level text -> list of (start, end)
    windows = collections.defaultdict(list)
    for kind, idx in [(k, i) for k, i, _ in a.file] + [tuple(x) for x in a.idx]:
        for i in read_idx(idx):
            m = WINDOW.search(i["time"])
            if m and ("acc" in i["time"] or "max" in i["time"] or "min" in i["time"] or "ave" in i["time"]):
                windows[(kind, i["name"], i["level"], i["time"].split()[-2] if len(i["time"].split()) > 2 else "")].append(
                    (int(m.group(1)), int(m.group(2))))

    def window_rule(r):
        if r["stat"] is None:
            return None
        spans = [w for (k, n, l, _), ws in windows.items() if k == r["file"] and n == r["wgrib2"] and l == r["wgrib2_level"] for w in ws]
        if not spans or all(s == 0 for s, _ in spans):
            return None
        lengths = {e - s for s, e in spans}
        if len(lengths) == 1:
            return f"last:{lengths.pop()}h"
        return "observed:" + ",".join(f"{s}-{e}" for s, e in sorted(set(spans)))

    fields = collections.OrderedDict()
    for r in records:
        key = (r["file"],) + identity(r) + (window_rule(r),)
        f = fields.get(key)
        if f is None:
            f = fields[key] = {"records": []}
        f["records"].append(r)

    out = []
    for key, f in fields.items():
        rs = f["records"]
        r0 = rs[0]
        idkey = "{}.{}.{}|{}|{}|{}|{}".format(r0["discipline"], r0["parameterCategory"], r0["parameterNumber"],
                                              r0["level_type"], r0["level2_type"], r0["stat"], r0["template"])
        # one entry per (first, second) surface pair, in NCEP's order; the second surface is one
        # value for the field, or one per level when it changes with the level (the writer's rule)
        pairs = list(dict.fromkeys((r["level"], r["level2"]) for r in rs))
        seconds = [l2 for _, l2 in pairs if l2 is not None]
        levels2 = seconds[:1] if len(set(seconds)) <= 1 else seconds
        d = collections.Counter(r["D"] for r in rs).most_common(1)[0][0]
        e = collections.Counter(r["E"] for r in rs).most_common(1)[0][0]
        row = {
            "file": r0["file"], "datset": DATSET[r0["file"]],
            "shortname": names.get(idkey, f"ncep:{r0['wgrib2']}:{r0['wgrib2_level']}"),
            "pname": r0["wgrib2"],
            "discipline": r0["discipline"], "category": r0["parameterCategory"], "number": r0["parameterNumber"],
            "ncep_local": r0["parameterCategory"] >= 192 or r0["parameterNumber"] >= 192,
            "level_type": r0["level_type"], "levels": [lv for lv, _ in pairs if lv is not None],
            "level2_type": r0["level2_type"], "levels2": levels2,
            "template": r0["template"], "stat": r0["stat"], "aerosol": r0["aerosol"],
            "window": key[-1], "decimal_scale": d, "binary_scale": e,
            "level_scale": r0["level_scale"], "level2_scale": r0["level2_scale"],
            "ncep_order": [r["order"] for r in rs if r["file_index"] == r0["file_index"]],
            "ncep_D_by_level": [r["D"] for r in rs] if len({r["D"] for r in rs}) > 1 else None,
        }
        out.append(row)
    doc = {
        "profile": "rrfs-field-set-from-ncep-inventories",
        "source": "NCEP RRFS output inventories and sections 4-5: " + ", ".join(i for _, i, _ in a.file),
        "files": {"prslev": "POSTPRS + POSTTWO", "natlev": "POSTNAT + POSTTWO", "testbed": "POSTTWO"},
        "fields": out,
    }
    json.dump(doc, open(a.out, "w", newline="\n"), indent=1)
    print(len(out), "fields,", len(records), "records")


if __name__ == "__main__":
    main()
