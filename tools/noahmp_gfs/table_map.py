#!/usr/bin/env python3
"""Extract, from ccpp-physics noahmp_tables.f90 (Apache-2.0), how read_mp_table_parameters fills each
*_table variable: its initial (bad) value and the namelist variable copied into it, with the index text.
Writes JSON used by woof.core.noahmp_gfs_tables to build the same tables from noahmptable.tbl in Python.

  table_map.py noahmp_tables.f90 > noahmp_gfs_table_map.json
"""
import json
import re
import sys

src = open(sys.argv[1]).read()
body = src[src.index("subroutine read_mp_table_parameters"):src.index("end subroutine read_mp_table_parameters")]
lines = []
for raw in body.splitlines():
    s = raw.split("!")[0].strip()
    if s:
        lines.append(s)
init, copy = {}, []
branch = None
for s in lines:
    low = s.lower()
    m = re.match(r'^(else)?if\s*\(\s*trim\((\w+)\)\s*==\s*"([^"]+)"\s*\)\s*then$', low)
    if m:
        branch = (m.group(2), m.group(3))
        continue
    if low.startswith("else") or low.startswith("endif") or low.startswith("end if"):
        branch = None if low.startswith("end") else branch
        continue
    m = re.match(r"^(\w+_table)\s*(\(([^)]*)\))?\s*=\s*(.+)$", low)
    if not m:
        continue
    tname, tidx, rhs = m.group(1), m.group(3), m.group(4).strip()
    if re.fullmatch(r"-?[0-9.]+(e[+-]?[0-9]+)?", rhs):
        init[tname] = float(rhs) if ("." in rhs or "e" in rhs) else int(rhs)
        continue
    m2 = re.match(r"^(\w+)\s*(\(([^)]*)\))?$", rhs)
    if not m2:
        raise SystemExit(f"unhandled: {s}")
    copy.append({"table": tname, "index": tidx, "src": m2.group(1), "src_index": m2.group(3)})
# the namelist groups and their members
groups = {}
for m in re.finditer(r"namelist\s*/\s*(\w+)\s*/(.*?)(?=\n\s*namelist|\n\s*!|\n\s*\n)", src, re.S | re.I):
    members = [x.strip().lower() for x in re.sub(r"&\s*\n", " ", m.group(2)).replace("&", " ").split(",") if x.strip()]
    groups[m.group(1).lower()] = members
json.dump({"source": "ccpp-physics physics/SFC_Models/Land/Noahmp/noahmp_tables.f90 read_mp_table_parameters",
           "dataset": "modified_igbp_modis_noah", "soil": "stas", "init": init, "copy": copy, "groups": groups},
          sys.stdout, indent=1)
