"""Cut a small oracle (inputs + Fortran reference outputs) from a full column test for the
engine's unit test.  usage: make_oracle.py cols.bin ref.bin cols.json out.npz [per_class]"""
import json
import sys

import numpy as np

import refio

cols, ref, man, out = sys.argv[1:5]
per = int(sys.argv[5]) if len(sys.argv) > 5 else 16
d = refio.read_input(cols)
r = refio.read_ref(ref)
m = json.load(open(man))
labels = np.asarray(m["labels"])
pick = []
for lab in sorted(set(labels)):
    idx = np.where(labels == lab)[0]
    pick.extend(idx[:per].tolist())
pick = np.asarray(sorted(pick))
o = {"pick": pick, "labels": labels[pick].astype("U32"), "hdr": d["hdr"], "cells": d["cells"][pick],
     "dt": d["dt"], "fhswr": d["fhswr"], "sec": d["sec"], "nmesh": d["nmesh"]}
for k in refio.COL1:
    o["in_" + k] = d[k][pick]
for k in refio.LEV + ("p_lev",):
    o["in_" + k] = d[k][pick]
for k, v in r.items():
    if isinstance(v, np.ndarray) and v.shape[0] == d["ncol"]:
        o["ref_" + k] = v[pick]
    elif not isinstance(v, np.ndarray):
        o["ref_" + k] = np.asarray(v)
np.savez_compressed(out, **o)
print(out, pick.size, sorted(set(o["labels"].tolist())))
