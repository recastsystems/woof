"""GFS Noah-MP tables, built in Python exactly as ccpp-physics read_mp_table_parameters builds them.

The GFS v17 land model (ccpp-physics ``noahmpdrv`` / ``module_sf_noahmplsm``, Apache-2.0; NOT the UCAR-licensed
Noah-MP v5) reads ``noahmptable.tbl`` with Fortran namelists into module arrays (``noahmp_tables``).  The GPU kernel
(``kernels/noahmp_gfs_gen.cuh``) reads those arrays from one device struct, ``NmpTables``, laid out as the
translator's layout file says.  This module fills that struct from the same table file:

* ``noahmp_gfs_table_map.json`` (made by tools/noahmp_gfs/table_map.py from noahmp_tables.f90) lists every
  ``*_table`` variable's initial value and the namelist variable copied into it, with its index text;
* the namelist reader below follows Fortran list-directed rules for what the file uses (comma or blank separated
  values, ``r*value`` repeats, quoted strings, ``!`` comments);
* the fpvs table is funcphys ``gpvs`` on Python's ``math`` (the platform libm, glibc on Linux, as gfortran calls it).

tests/test_noahmp_gfs.py checks both against the Fortran reader's own dump, word for word.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

KDIR = Path(__file__).resolve().parent / "kernels" / "noahmp_gfs"
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


def read_namelists(path: str | Path) -> dict[str, dict[str, list]]:
    text = Path(path).read_text(encoding="latin-1")
    lines = [ln.split("!", 1)[0] for ln in text.splitlines()]
    text = "\n".join(lines)
    groups: dict[str, dict[str, list]] = {}
    for m in re.finditer(r"&(\w+)(.*?)\n\s*/", text, re.S):
        name = m.group(1).lower()
        body = m.group(2)
        vals: dict[str, list] = {}
        # split "name = values" pairs; a name starts a new entry
        parts = re.split(r"(?m)(?:^|[\s,])([A-Za-z_]\w*)\s*=", body)
        it = iter(parts[1:])
        for key, rest in zip(it, it):
            toks = re.findall(r"'[^']*'|\"[^\"]*\"|[^\s,]+", rest)
            out = []
            for t in toks:
                if t[0] in "'\"":
                    out.append(t[1:-1])
                    continue
                rep = 1
                if "*" in t:
                    r, t = t.split("*", 1)
                    rep = int(r)
                v = t.replace("d", "e").replace("D", "e")
                try:
                    x = int(v) if re.fullmatch(r"[+-]?\d+", v) else float(v)
                except ValueError:
                    x = t
                out.extend([x] * rep)
            vals[key.lower()] = out
        groups[name] = vals
    return groups


def _slice(text: str | None, env: dict[str, int]):
    """Fortran index text -> tuple of numpy slices/ints (0-based)."""
    if text is None:
        return None
    out = []
    for part in text.split(","):
        part = part.strip()
        if part == ":":
            out.append(slice(None))
        elif ":" in part:
            lo, hi = part.split(":")
            lo = env.get(lo.strip(), None) if not lo.strip().lstrip("-").isdigit() else int(lo)
            hi = env.get(hi.strip(), None) if not hi.strip().lstrip("-").isdigit() else int(hi)
            out.append(slice(lo - 1, hi))
        else:
            out.append(int(part) - 1)
    return tuple(out)


def build_tables(tbl: str | Path, layout: dict, table_map: dict) -> dict[str, np.ndarray]:
    nml = read_namelists(tbl)
    want = {"noahmp_modis_veg_categories", "noahmp_modis_parameters", "noahmp_stas_soil_categories",
            "noahmp_soil_stas_parameters", "noahmp_general_parameters", "noahmp_rad_parameters",
            "noahmp_global_parameters", "noahmp_irrigation_parameters", "noahmp_crop_parameters",
            "noahmp_tiledrain_parameters", "noahmp_optional_parameters"}
    src: dict[str, list] = {}
    for g in want:
        for k, v in nml.get(g, {}).items():
            src[k] = v
    env = {"nveg": int(src["nveg"][0]), "slcats": int(src["slcats"][0]),
           "num_slope": 9, "nsoiltype": int(src.get("nsoiltype", [0])[0]) if "nsoiltype" in src else 0}
    tabs: dict[str, np.ndarray] = {}
    for t in layout["tables"]:
        if t["module"] != "noahmp_tables":
            continue
        shape = tuple(hi - lo + 1 for lo, hi in t["dims"]) or ()
        dt = np.int32 if t["ctype"] == "int" else np.float64
        init = table_map["init"].get(t["name"], 0)
        tabs[t["name"]] = np.full(shape, init, dtype=dt) if shape else np.array(init, dtype=dt)
    for c in table_map["copy"]:
        name, s = c["table"], c["src"]
        if name not in tabs:
            continue
        # a namelist variable the file does not set keeps the reader's local value: zero with gfortran
        # (measured: irri_table, the only such case in this table file)
        val = np.asarray([x for x in src[s]] if s in src else [0] * 64, dtype=tabs[name].dtype)
        si = _slice(c["src_index"], env)
        if si is not None:
            val = val[si[0]] if len(si) == 1 else val
        ti = _slice(c["index"], env)
        if ti is None:
            if tabs[name].ndim == 0:
                tabs[name] = np.array(val.reshape(-1)[0], dtype=tabs[name].dtype)
            else:
                n = min(tabs[name].size, val.size)
                flat = tabs[name].reshape(-1, order="F")
                flat[:n] = val[:n]
                tabs[name] = flat.reshape(tabs[name].shape, order="F")
        else:
            tgt = tabs[name][ti]
            n = tgt.size if hasattr(tgt, "size") else 1
            if n == 1 and not hasattr(tgt, "shape"):
                tabs[name][ti] = val.reshape(-1)[0]
            else:
                tabs[name][ti] = val.reshape(-1)[:n] if val.size >= n else np.pad(val, (0, n - val.size))
    return tabs


#: The land heat correction's table rows (option word HEAT; woof.core.noahmp_gfs, LAND HEAT): the values NOAA's
#: operational Noah holds for the same IGBP types (ccpp-physics 8b1a00854f set_soilveg.f: RSMTBL, RGLTBL, LAI_DATA),
#: 0-based type -> value.  noahmptable.tbl gives woody savanna shrubland's 300 s/m, and both savannas the leaf-area
#: cycle of a mid-latitude deciduous forest, 0.2 at its lowest: under GFS's own forcing (1 Oct 2025, warm day land)
#: woody savanna then evaporated 126 W/m2 where GFS has 246, and 236 with these rows.
SAVANNA_RS = {7: 70.0}
SAVANNA_RGL = {7: 65.0}
SAVANNA_LAI_MIN = {7: 3.0, 8: 3.0}


def land_tables(tabs: dict[str, np.ndarray], options: dict) -> dict[str, np.ndarray]:
    """``tabs`` for the option set a build of the land model runs: the savanna rows above with HEAT 1, NOAA's table
    as written with HEAT 0.  Every build, the derivative's included, packs its tables through here."""
    if int(options.get("HEAT", 0)) != 1:
        return tabs
    out = dict(tabs)
    for name, rows in (("rs_table", SAVANNA_RS), ("rgl_table", SAVANNA_RGL)):
        out[name] = tabs[name].copy()
        for veg, value in rows.items():
            out[name][veg] = value
    out["laim_table"] = tabs["laim_table"].copy()
    for veg, value in SAVANNA_LAI_MIN.items():
        out["laim_table"][veg] = np.maximum(tabs["laim_table"][veg], value)
    return out


def pack_tables(tabs: dict[str, np.ndarray], layout: dict, fp32: bool = False) -> np.ndarray:
    fields = []
    for t in layout["tables"]:
        dt = {"int": np.int32, "real_t": np.float32 if fp32 else np.float64, "double": np.float64,
              "bool": np.bool_}[t["ctype"]]
        fields.append((t["name"], dt, (t["count"],)) if t["dims"] else (t["name"], dt))
    rec = np.zeros(1, np.dtype(fields, align=True))
    for t in layout["tables"]:
        if t["name"] in tabs:
            v = tabs[t["name"]]
            rec[t["name"]] = v.reshape(-1, order="F") if t["dims"] else v
    return rec


# ---- funcphys fpvs table (gpvs): 7501 nodes from 180 K to 330 K -------------------------------------------
CON_TTP, CON_PSAT = 2.7316e2, 6.1078e2
CON_CVAP, CON_CLIQ, CON_CSOL = 1.8460e3, 4.1855e3, 2.1060e3
CON_HVAP, CON_HFUS, CON_RV = 2.5000e6, 3.3358e5, 4.6150e2


def fpvsx(t: float) -> float:
    tliq = CON_TTP
    tice = CON_TTP - 20.0
    dldtl = CON_CVAP - CON_CLIQ
    heatl = CON_HVAP
    xponal = -dldtl / CON_RV
    xponbl = -dldtl / CON_RV + heatl / (CON_RV * CON_TTP)
    dldti = CON_CVAP - CON_CSOL
    heati = CON_HVAP + CON_HFUS
    xponai = -dldti / CON_RV
    xponbi = -dldti / CON_RV + heati / (CON_RV * CON_TTP)
    tr = CON_TTP / t
    if t >= tliq:
        return CON_PSAT * (math.pow(tr, xponal)) * math.exp(xponbl * (1.0 - tr))
    if t < tice:
        return CON_PSAT * (math.pow(tr, xponai)) * math.exp(xponbi * (1.0 - tr))
    w = (t - tice) / (tliq - tice)
    pvl = CON_PSAT * (math.pow(tr, xponal)) * math.exp(xponbl * (1.0 - tr))
    pvi = CON_PSAT * (math.pow(tr, xponai)) * math.exp(xponbi * (1.0 - tr))
    return w * pvl + (1.0 - w) * pvi


def fpvs_table() -> np.ndarray:
    nx = 7501
    xmin, xmax = 180.0, 330.0
    xinc = (xmax - xmin) / (nx - 1)
    c2 = 1.0 / xinc
    c1 = 1.0 - xmin * c2
    tb = np.array([fpvsx(xmin + (j - 1) * xinc) for j in range(1, nx + 1)], dtype=np.float64)
    rec = np.zeros(1, np.dtype([("c1", np.float64), ("c2", np.float64), ("tb", np.float64, (nx,))], align=True))
    rec["c1"], rec["c2"], rec["tb"] = c1, c2, tb
    return rec


def load_layout() -> dict:
    return json.loads((KDIR / "noahmp_gfs_layout.json").read_text())


def load_table_map() -> dict:
    return json.loads((KDIR / "noahmp_gfs_table_map.json").read_text())
