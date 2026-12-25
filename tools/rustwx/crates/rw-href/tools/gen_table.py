#!/usr/bin/env python3
"""Build woof/data/ncep_suite/href_conus_v3.tsv from archived NCEP HREF files (tooling).

Reads the section 4/5 identity of every record of NCEP's HREF CONUS files
at one hourly forecast hour (f01: NCEP's hourly variable table) and one
3-hourly hour (f24: the 3-hourly table, every window), plus their wgrib2
inventories for the text, and writes one row per record with the method
that computes it.  Byte parsing only; no GRIB decoding.

    gen_table.py --ref DIR --idx DIR --out woof/data/ncep_suite/href_conus_v3.tsv
"""
import argparse
import pathlib
import struct

# lpmm is the localized PMM written fresh from Clark (2017) (rw-href src/lpmm.rs).
TYPES = ["mean", "pmmn", "sprd", "prob", "lpmm", "avrg", "eas"]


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
             dcode=0, ptype=0, lsc=0, lval=0, usc=0, uval=0, win=0,
             E=sgn16(s5[15:17]), D=sgn16(s5[17:19]))
    o = 34
    if pdt in (2, 12):
        r["dcode"] = s4[34]
        o = 36
    elif pdt in (5, 9):
        r["ptype"] = s4[36]
        r["lsc"], r["lval"] = s4[37], sgn32(s4[38:42])
        r["usc"], r["uval"] = s4[42], sgn32(s4[43:47])
        o = 47
    if pdt in (9, 12):
        # end time (7), n ranges (1), missing (4), then the first range:
        # process, increment type, unit, length(4), incr unit, incr(4)
        q = o + 7 + 1 + 4
        r["win"] = struct.unpack(">I", s4[q + 3:q + 7])[0]
    return r


INPUT = {
    ("REFD", "1000 m above ground"): "refd1km",
    ("MAXREF", "1000 m above ground"): "maxref_1h",
    ("REFC", "entire atmosphere (considered as a single layer)"): "refc",
    ("RETOP", "entire atmosphere (considered as a single layer)"): "retop",
    ("MXUPHL", "5000-2000 m above ground"): "mxuphl_1h",
    ("MAXUVV", "400-1000 mb"): "maxuvv_1h",
    ("CAPE", "90-0 mb above ground"): "cape_90",
    ("CAPE", "180-0 mb above ground"): "cape_180",
    ("CAPE", "surface"): "cape_sfc",
    ("CIN", "90-0 mb above ground"): "cin_90",
    ("CIN", "180-0 mb above ground"): "cin_180",
    ("CIN", "surface"): "cin_sfc",
    ("HLCY", "3000-0 m above ground"): "hlcy3",
    ("MSLET", "mean sea level"): "mslp",
    ("HGT", "cloud base"): "hgt_cbase",
    ("HGT", "cloud ceiling"): "hgt_ceil",
    ("HGT", "surface"): "hgt_sfc",
    ("SOILW", "0-0.1 m below ground"): "soilw",
    ("TSOIL", "0-0.1 m below ground"): "tsoil",
    ("VVEL", "700-500 mb"): "momg_700_500",
    ("TMP", "2 m above ground"): "t2",
    ("TMP", "surface"): "tsfc",
    ("DPT", "2 m above ground"): "d2",
    ("PWAT", "entire atmosphere (considered as a single layer)"): "pwat",
    ("VIS", "surface"): "vis",
    ("LCDC", "low cloud layer"): "lcdc",
    ("MCDC", "middle cloud layer"): "mcdc",
    ("HCDC", "high cloud layer"): "hcdc",
    ("TCDC", "entire atmosphere (considered as a single layer)"): "tcdc",
    ("APCP", "surface"): "apcp",
    ("WEASD", "surface"): "weasd",
    ("CRAIN", "surface"): "crain",
    ("CFRZR", "surface"): "cfrzr",
    ("CICEP", "surface"): "cicep",
    ("CSNOW", "surface"): "csnow",
    ("WIND", "10 m above ground"): "wind_10m",
    ("WIND", "80 m above ground"): "wind_80m",
    ("WIND", "850-300 mb"): "mwind_850_300",
    ("VWSH", "surface"): "llws",
    ("VWSH", "0-6000 m above ground"): "bshear_0_6",
    ("HINDEX", "surface"): "haines",
    ("LTNG", "surface"): "ltng",
    ("FLGHT", "surface"): "flight",
    ("JFWPRB", "10 m above ground"): "jfw",
}
ISOBARIC = {"HGT": "hgt", "UGRD": "ugrd", "VGRD": "vgrd", "VVEL": "vvel", "TMP": "tmp", "DPT": "dpt", "RH": "rh", "WIND": "wind"}
COND = {"vis": 24056.0, "hgt_ceil": 20000.0, "hgt_cbase": 20000.0}
# neighbourhood max radius and Gaussian (nbr, sigma) for NCEP's
# "Neighborhood Probability" records (hrefv3 variable table signals:
# A -> max r=8, smooth 5/5; K -> r=4, 3/3; L -> r=2, 2/2)
NP = {"refd1km": (8, 5, 5), "maxref_1h": (8, 5, 5), "refc": (8, 5, 5), "retop": (8, 5, 5), "mxuphl_1h": (8, 5, 5),
      "apcp": (8, 5, 5), "weasd": (4, 3, 3), "wind_10m": (2, 2, 2)}
# point probabilities NCEP smooths (MXUV P/A: Gsmoothing nbr 1, sigma 5)
PSMOOTH = {"maxuvv_1h": (1, 5)}


def input_key(name, level):
    if (name, level) in INPUT:
        return INPUT[(name, level)]
    if level.endswith(" mb") and "-" not in level and name in ISOBARIC:
        return f"{ISOBARIC[name]}_{level.split()[0]}"
    raise SystemExit(f"no member field for {name} / {level}")


def method_of(ftype, key, r, name):
    t1 = t2 = 0.0
    nbr, gnbr, gsig, op = 0, 0, 0, "-"
    if ftype in ("mean", "sprd"):
        m = ftype
        if key in COND:
            m = "cmean" if ftype == "mean" else "csprd"
            t1 = COND[key]
    elif ftype == "pmmn":
        m = "pmm"
    elif ftype in ("lpmm", "avrg"):
        m = ftype
    elif ftype in ("prob", "eas"):
        lo = r["lval"] / 10 ** r["lsc"]
        up = r["uval"] / 10 ** r["usc"]
        pt = r["ptype"]
        if name == "JFWPRB":
            op, t1 = "eq", 1.0
        elif pt == 0:
            op, t1 = "le", lo
        elif pt == 1:
            op, t1 = "ge", up
        elif pt == 2 and r["uval"] == 0:
            op, t1 = "eq", lo
        elif pt == 2:
            op, t1, t2 = "range", lo, up
        elif pt == 3:
            op, t1 = "ge", lo
        else:
            op, t1 = "le", up
        if ftype == "eas":
            m = "eas"
        else:
            m = "prob"
            if r["tgp"] == 194:
                nbr, gnbr, gsig = NP[key]
            elif key in PSMOOTH:
                gnbr, gsig = PSMOOTH[key]
    else:
        raise SystemExit(ftype)
    return m, op, t1, t2, nbr, gnbr, gsig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--idx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cycle", default="t00z")
    a = ap.parse_args()
    cols = ["set", "file", "seq", "disc", "pdt", "cat", "num", "tgp", "s1t", "s1s", "s1v", "s2t", "s2s", "s2v", "dcode",
            "ptype", "lsc", "lval", "usc", "uval", "win", "E", "D", "method", "input", "op", "t1", "t2", "nbr", "gnbr",
            "gsig", "name", "level", "extra"]
    out = ["\t".join(cols)]
    for set_name, fh in (("hourly", "01"), ("three", "24")):
        for ft in TYPES:
            g = pathlib.Path(a.ref) / f"href.{a.cycle}.conus.{ft}.f{fh}.grib2"
            ix = pathlib.Path(a.idx) / f"href.{a.cycle}.conus.{ft}.f{fh}.grib2.idx"
            lines = [l for l in ix.read_text().splitlines() if l.strip()]
            recs = [parse(d, s) for d, s in messages(g.read_bytes())]
            if len(recs) != len(lines):
                raise SystemExit(f"{g}: {len(recs)} messages vs {len(lines)} inventory lines")
            for seq, (r, line) in enumerate(zip(recs, lines), 1):
                f = line.split(":")
                name, level = f[3], f[4]
                extra = ":".join(f[6:])
                extra = extra.replace("prob fcst 0/10", "prob fcst 0/{m}").replace("prob fcst 0/7", "prob fcst 0/{m}")
                key = input_key(name, level)
                m, op, t1, t2, nbr, gnbr, gsig = method_of(ft, key, r, name)
                row = [set_name, ft, seq, r["disc"], r["pdt"], r["cat"], r["num"], r["tgp"], r["s1t"], r["s1s"], r["s1v"],
                       r["s2t"], r["s2s"], r["s2v"], r["dcode"], r["ptype"], r["lsc"], r["lval"], r["usc"], r["uval"],
                       r["win"], r["E"], r["D"], m, key, op, f"{t1:g}", f"{t2:g}", nbr, gnbr, gsig, name, level, extra]
                out.append("\t".join(str(x) for x in row))
    hdr = ("# NCEP HREF v3 CONUS product set, one row per record in NCEP's file order.\n"
           "# Generated by tools/gen_table.py from NCEP's archived href.t00z.conus.*.f01/f24 files (2026-11-02/03).\n")
    pathlib.Path(a.out).write_text(hdr + "\n".join(out) + "\n")
    print(f"wrote {a.out}: {len(out) - 1} rows")


if __name__ == "__main__":
    main()
