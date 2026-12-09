#!/usr/bin/env python3
"""Build the SREF v7.1 ensprod product table (rw-href table format) from NCEP's archived SREF ensprod files.

NCEP's SREF ensprod files hold every forecast hour of a cycle in one file (sref.tCCz.pgrb212.<type>_3hrly.grib2).
This reads the records of one forecast hour (f24, which carries every accumulation window of the 3-hourly table)
from each archived file with its wgrib2 inventory, and writes one row per record in NCEP's order, with the section
4/5 identity copied from NCEP's bytes and the method that computes it (mean, sprd, prob, max, min, mode, pNN),
in the column layout of rw-href's tables/href_conus_v3.tsv (rw-href/src/table.rs), plus the SREF-only methods.
Byte parsing only (tooling): no GRIB decoding.

    gen_sref_table.py --ref DIR --idx DIR --out sref_212_v7.tsv [--fh 24] [--types mean,spread,prob]
"""
import argparse
import pathlib
import struct


def messages(buf):
    off = 0
    while True:
        i = buf.find(b"GRIB", off)
        if i < 0:
            return
        tot = struct.unpack(">Q", buf[i + 8:i + 16])[0]
        msg = buf[i:i + tot]
        p, secs = 16, {}
        while p < tot - 4:
            ln = struct.unpack(">I", msg[p:p + 4])[0]
            secs.setdefault(msg[p + 4], msg[p:p + ln])
            p += ln
        yield msg[6], secs
        off = i + tot


def sgn16(b):
    v = struct.unpack(">H", b)[0]
    return -(v & 0x7FFF) if v & 0x8000 else v


def sgn32(b):
    v = struct.unpack(">I", b)[0]
    return -(v & 0x7FFFFFFF) if v & 0x80000000 else v


def parse(disc, s):
    s4, s5 = s[4], s[5]
    pdt = struct.unpack(">H", s4[7:9])[0]
    r = dict(disc=disc, pdt=pdt, cat=s4[9], num=s4[10], tgp=s4[11],
             s1t=s4[22], s1s=s4[23], s1v=struct.unpack(">I", s4[24:28])[0],
             s2t=s4[28], s2s=s4[29], s2v=struct.unpack(">I", s4[30:34])[0],
             dcode=0, ptype=0, lsc=0, lval=0, usc=0, uval=0, win=0, E=sgn16(s5[15:17]), D=sgn16(s5[17:19]))
    o = 34
    if pdt in (2, 12):
        r["dcode"] = s4[34]
        o = 36
    elif pdt in (5, 9):
        r["ptype"] = s4[36]
        r["lsc"], r["lval"] = s4[37], sgn32(s4[38:42])
        r["usc"], r["uval"] = s4[42], sgn32(s4[43:47])
        o = 47
    if pdt in (9, 12, 8, 11):
        q = o + 7 + 1 + 4
        r["win"] = struct.unpack(">I", s4[q + 3:q + 7])[0]
        if s4[q + 2] == 2:  # window length in days (NCEP writes the 0-1 day bucket so)
            r["win"] *= 24
    return r


# member field keys (the names rw-href's member sources table maps to member records)
INPUT = {
    ("UGRD", "10 m above ground"): "u10", ("VGRD", "10 m above ground"): "v10",
    ("PRMSL", "mean sea level"): "prmsl", ("MSLET", "mean sea level"): "mslp",
    ("RH", "2 m above ground"): "rh2", ("TMP", "2 m above ground"): "t2", ("DPT", "2 m above ground"): "d2",
    ("CAPE", "surface"): "cape_sfc", ("CIN", "surface"): "cin_sfc", ("HLCY", "3000-0 m above ground"): "hlcy3",
    ("PLI", "30-0 mb above ground"): "pli_30", ("4LFTX", "surface"): "lftx4", ("LFTX", "surface"): "lftx",
    ("PWAT", "entire atmosphere (considered as a single layer)"): "pwat", ("VIS", "surface"): "vis",
    ("HGT", "cloud ceiling"): "hgt_ceil", ("HGT", "cloud top"): "hgt_ctop", ("HGT", "cloud base"): "hgt_cbase",
    ("HGT", "surface"): "hgt_sfc",
    ("CRAIN", "surface"): "crain", ("CFRZR", "surface"): "cfrzr", ("CICEP", "surface"): "cicep",
    ("CSNOW", "surface"): "csnow", ("APCP", "surface"): "apcp", ("SNOL", "surface"): "snol",
    ("WEASD", "surface"): "weasd", ("WIND", "10 m above ground"): "wind_10m",
    ("HGT", "850-1000 mb"): "thk_1000_850", ("HGT", "500-1000 mb"): "thk_1000_500",
    ("HGT", "700-850 mb"): "thk_850_700", ("VWSH", "0 sigma level"): "llws", ("CWORK", "0 m above ground"): "fog",
    ("REFC", "entire atmosphere (considered as a single layer)"): "refc", ("REFC", "entire atmosphere"): "refc",
    ("RETOP", "entire atmosphere (considered as a single layer)"): "retop", ("RETOP", "entire atmosphere"): "retop",
    ("TCDC", "entire atmosphere (considered as a single layer)"): "tcdc", ("TCDC", "entire atmosphere"): "tcdc",
    ("PTYPE", "surface"): "ptype", ("TSTM", "surface"): "tstm",
}
ISOBARIC = {"HGT": "hgt", "UGRD": "ugrd", "VGRD": "vgrd", "TMP": "tmp", "DPT": "dpt", "RH": "rh", "WIND": "wind",
            "ABSV": "absv", "ICIP": "icing", "TURB": "cat"}
FILE_TYPE = {"mean": "mean", "spread": "sprd", "prob": "prob", "max": "max", "min": "min", "mod": "mode",
             "p10": "p10", "p25": "p25", "p50": "p50", "p75": "p75", "p90": "p90"}


def input_key(name, level):
    if name.startswith("var discipline=3") and "parmcat=16 parm=196" in name:
        return "refc"          # NCEP's SREF prob file writes composite reflectivity with discipline 3 (as NCEP's own bytes)
    if (name, level) in INPUT:
        return INPUT[(name, level)]
    if level.endswith(" mb") and "-" not in level and name in ISOBARIC:
        return f"{ISOBARIC[name]}_{level.split()[0]}"
    if level.endswith(" m above ground") and "-" not in level and name in ("TMP", "RH", "UGRD", "VGRD", "SPFH"):
        return f"{name.lower()}_{level.split()[0]}m"
    if level.endswith("mb above ground"):
        a, b = level.split()[0].split("-")
        return f"{ISOBARIC.get(name, name.lower())}_pbl_{a}_{b}"
    return f"{name.lower()}_{level.replace(' ', '_').replace('(', '').replace(')', '')}"


def method_of(ftype, r):
    t1 = t2 = 0.0
    op = "-"
    m = FILE_TYPE[ftype]
    if ftype == "prob":
        lo = r["lval"] / 10 ** r["lsc"]
        up = r["uval"] / 10 ** r["usc"]
        pt = r["ptype"]
        if pt == 0:
            op, t1 = "le", lo
        elif pt == 1:
            op, t1 = "ge", up
        elif pt == 2:
            op, t1, t2 = ("eq", lo, 0.0) if r["uval"] == 0 or lo == up else ("range", lo, up)
        elif pt == 3:
            op, t1 = "ge", lo
        else:
            op, t1 = "le", up
    return m, op, t1, t2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="folder with NCEP's sref.tCCz.pgrb212.<type>_3hrly.grib2 files")
    ap.add_argument("--idx", required=True, help="folder with their .idx inventories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cycle", default="t03z")
    ap.add_argument("--grid", default="212")
    ap.add_argument("--fh", type=int, default=24)
    ap.add_argument("--types", default="mean,spread,prob")
    a = ap.parse_args()
    cols = ["set", "file", "seq", "disc", "pdt", "cat", "num", "tgp", "s1t", "s1s", "s1v", "s2t", "s2s", "s2v",
            "dcode", "ptype", "lsc", "lval", "usc", "uval", "win", "E", "D", "method", "input", "op", "t1", "t2",
            "nbr", "gnbr", "gsig", "name", "level", "extra"]
    out = ["\t".join(cols)]
    tag = f"{a.fh} hour fcst"
    for ft in a.types.split(","):
        g = pathlib.Path(a.ref) / f"sref.{a.cycle}.pgrb{a.grid}.{ft}_3hrly.grib2"
        ix = pathlib.Path(a.idx) / f"sref.{a.cycle}.pgrb{a.grid}.{ft}_3hrly.grib2.idx"
        lines = [l for l in ix.read_text().splitlines() if l.strip()]
        recs = [parse(d, s) for d, s in messages(g.read_bytes())]
        if len(recs) != len(lines):
            raise SystemExit(f"{g}: {len(recs)} messages vs {len(lines)} inventory lines")
        seq = 0
        for r, line in zip(recs, lines):
            f = line.split(":")
            name, level, when = f[3], f[4], f[5]
            if not (when == tag or when.endswith(f"-{a.fh} hour acc fcst") or when.endswith(f"-{a.fh} hour max fcst")
                    or when.endswith(f"-{a.fh} hour min fcst")
                    or (a.fh % 24 == 0 and when.endswith(f"-{a.fh // 24} day acc fcst"))):
                continue
            seq += 1
            extra = ":".join(f[6:])
            for n in (26, 21, 22, 13):
                extra = extra.replace(f"prob fcst 0/{n}", "prob fcst 0/{m}").replace(f"prob fcst 1/{n}", "prob fcst 1/{m}")
            key = input_key(name, level)
            m, op, t1, t2 = method_of(ft, r)
            win = r["win"] if r["pdt"] in (8, 9, 11, 12) else 0
            row = ["three", ft, seq, r["disc"], r["pdt"], r["cat"], r["num"], r["tgp"], r["s1t"], r["s1s"],
                   r["s1v"], r["s2t"], r["s2s"], r["s2v"], r["dcode"], r["ptype"], r["lsc"], r["lval"], r["usc"],
                   r["uval"], win, r["E"], r["D"], m, key, op, f"{t1:g}", f"{t2:g}", 0, 0, 0, name, level, extra]
            out.append("\t".join(str(x) for x in row))
    hdr = (f"# NCEP SREF v7.1 ensprod product set on grid {a.grid}, one row per record of one forecast hour in NCEP's\n"
           f"# file order (sref.{a.cycle}.pgrb{a.grid}.<type>_3hrly.grib2 at f{a.fh:02d}), rw-href table layout.\n"
           "# Generated by gen_sref_table.py from NCEP's archived sref.20261103/03 ensprod files.\n")
    pathlib.Path(a.out).write_text(hdr + "\n".join(out) + "\n")
    print(f"wrote {a.out}: {len(out) - 1} rows")


if __name__ == "__main__":
    main()
