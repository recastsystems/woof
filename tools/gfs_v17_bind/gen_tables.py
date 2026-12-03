"""Generate the gfs_v17 binding tables from ccpp-physics 8b1a0085 (Apache-2.0) metadata.

usage: python tools/gfs_v17_bind/gen_tables.py R   (R = the reference harness root: R/gen/metagen.py,
       R/src/ccpp-physics, R/drivers/phys_chain_full.txt)

Writes, beside the engine package:
  woof/data/gfs_v17_ccpp_meta.json     every _run argument (local name, standard name, dims, type, intent) of the
                                        43 schemes of the GFS v17 TEMPO physics chain
  woof/data/gfs_v17_surface_map.json   for each surface-group scheme, the GfsSurface buffer field each of its
                                        arguments is (tools/gfs_surface_ref/gs_ref_driver.F90 calls), with the
                                        argument's standard name and intent
"""
import json
import os
import re
import sys

R = os.path.abspath(sys.argv[1])
ENG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(R, "gen"))
import metagen  # noqa: E402  (the harness's .meta parser)

tidx, _ = metagen.index_meta([os.path.join(R, "src", "ccpp-physics", "physics")])
chain = open(os.path.join(R, "drivers", "phys_chain_full.txt")).read().strip()
names = []
for grp, _n in metagen.parse_chain(chain):
    names += grp
names += ["sfc_ocean"]
meta = {}
for s in dict.fromkeys(names):
    t = s + "_run"
    if t not in tidx:
        continue
    path, args = tidx[t]
    meta[s] = {"meta": path.split("physics/", 1)[1], "args": [
        {k: a.get(k) for k in ("local_name", "standard_name", "dimensions", "type", "kind", "intent", "optional")}
        for a in args if a.get("standard_name") not in ("ccpp_error_message", "ccpp_error_code")]}
json.dump({"source": "ufs-community/ccpp-physics 8b1a0085 .meta (Apache-2.0): _run argument tables of the "
                     "GFS v17 TEMPO physics chain", "schemes": meta},
          open(os.path.join(ENG, "woof", "data", "gfs_v17_ccpp_meta.json"), "w"), indent=0)

cu = open(os.path.join(ENG, "woof", "core", "kernels", "gfs_surface.cu")).read()
F = set(re.findall(r"X\((\w+)\)", re.search(r"#define GFS_SFC_FIELDS\(X\)(.*?)\n\n", cu, re.S).group(1)))
src = open(os.path.join(ENG, "tools", "gfs_surface_ref", "gs_ref_driver.F90")).read()
src = re.sub(r"&\s*\n\s*&?", " ", src)
smap = {}
for m in re.finditer(r"call\s+(\w+)_run\s*\((.*?)\)\s*\n", src, re.S | re.I):
    s, body = m.group(1), m.group(2)
    if s not in meta:
        continue
    argmeta = {a["local_name"].lower(): a for a in meta[s]["args"]}
    mp = {}
    for am in re.finditer(r"(\w+)\s*=\s*(S\(:,\s*F_(\w+)\)|(\w+))", body):
        arg = am.group(1).lower()
        fld = am.group(3) or am.group(4)
        if fld in F and arg in argmeta:
            a = argmeta[arg]
            mp[fld] = {"arg": arg, "standard_name": a["standard_name"], "intent": a["intent"], "type": a["type"]}
    smap[s] = mp
json.dump({"source": "tools/gfs_surface_ref/gs_ref_driver.F90 calls x ccpp-physics 8b1a0085 .meta",
           "schemes": smap}, open(os.path.join(ENG, "woof", "data", "gfs_v17_surface_map.json"), "w"), indent=1)
print(len(meta), "schemes;", {k: len(v) for k, v in smap.items()})
