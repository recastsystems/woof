"""The global ingest reads the aircraft reports the public files hold (WOOF-RDA 1.2.8).

THE BREAKAGE THIS PREVENTS: the non-restricted GDAS prepBUFR (``prepbufr.gdas.*.nr``, NCAR ds337.0) carries no
AIRCAR (MDCRS ACARS) message at all, so a global 4D-Var fed from it alone had about 550-800 aircraft reports an hour
where GDAS has tens of thousands (1.2.7: 558 in 2023-03-31 12-13Z). The GDAS aircraft dumps of NCAR ds351.0
(``gdas.aircar`` and ``gdas.aircft``) carry them; the ingest now reads them from the raw folder.

The counts are checked against two decoders that share nothing with the ingest's C walker: the reports of each
message type read from the messages' Sections 1 and 3 alone (no Section 4), and a Python walk of Section 4 for a
sample of messages. The data tests need the files: set ``WOOF_RDA_TEST_AIRCRAFT_DUMP`` to a dump
(``gdas.aircar.tHHz.YYYYMMDD.bufr`` or ``gdas.aircft...``) and ``WOOF_RDA_TEST_PREPBUFR`` to a ``prepbufr*.nr``.
"""
from __future__ import annotations

import collections
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

oi = pytest.importorskip("woof_rda.engines.global_4dvar.obs_ingest")

DUMP = os.environ.get("WOOF_RDA_TEST_AIRCRAFT_DUMP", "")
PREPBUFR = os.environ.get("WOOF_RDA_TEST_PREPBUFR", "")
needs_gcc = pytest.mark.skipif(shutil.which("gcc") is None, reason="the ingest's helper is compiled with gcc")
WIDE = (-1.0e12, 1.0e12)


# ------------------------------------------------------------------------------------------------------------------
# An independent reader: message headers, and a Python walk of Section 4
# ------------------------------------------------------------------------------------------------------------------
def _desc(f0: int) -> str:
    return f"{f0 >> 14}{(f0 >> 8) & 63:02d}{f0 & 255:03d}"


def _messages(buf: bytes):
    pos = 0
    while True:
        i = buf.find(b"BUFR", pos)
        if i < 0:
            return
        length = int.from_bytes(buf[i + 4:i + 7], "big")
        ed = buf[i + 7]
        s1 = i + 8
        l1 = int.from_bytes(buf[s1:s1 + 3], "big")
        cat = buf[s1 + (10 if ed == 4 else 8)]
        has_s2 = (buf[s1 + 9] if ed == 4 else buf[s1 + 7]) & 0x80
        s3 = s1 + l1
        if has_s2:
            s3 += int.from_bytes(buf[s3:s3 + 3], "big")
        l3 = int.from_bytes(buf[s3:s3 + 3], "big")
        nsub = int.from_bytes(buf[s3 + 4:s3 + 6], "big")
        descs = [_desc(int.from_bytes(buf[k:k + 2], "big")) for k in range(s3 + 7, s3 + l3 - 1, 2)]
        s4 = s3 + l3
        l4 = int.from_bytes(buf[s4:s4 + 3], "big")
        yield cat, nsub, descs, buf[s4 + 4:s4 + l4]
        pos = i + length


def _header_counts(path: Path, tab_d: dict) -> collections.Counter:
    """Reports of each message type, from Sections 1 and 3 alone (the type is the root descriptor after BYTCNT)."""
    name = {f: m for f, (m, _) in tab_d.items()}
    out: collections.Counter = collections.Counter()
    for cat, nsub, descs, _ in _messages(path.read_bytes()):
        if cat != 11 and len(descs) > 1:
            out[name.get(descs[1], descs[1])] += nsub
    return out


class _Bits:
    def __init__(self, data: bytes):
        self.v = int.from_bytes(data, "big")
        self.n = len(data) * 8
        self.p = 0

    def read(self, w: int) -> int:
        if w <= 0:
            return 0
        if self.p + w > self.n:
            self.p += w
            return (1 << w) - 1
        out = (self.v >> (self.n - self.p - w)) & ((1 << w) - 1)
        self.p += w
        return out


def _walk(data: bytes, nsub: int, root: str, tab_b: dict, tab_d: dict, want: set[str]):
    """Each subset's first non-missing value of the wanted elements, in the order they were met."""
    bits = _Bits(data)
    for _ in range(nsub):
        start = bits.p
        nbytes = bits.read(16)
        op = {"w": 0, "s": 0, "o": 0}
        vals: dict[str, object] = {}

        def run(fxy: str) -> None:
            if fxy[0] == "2":
                x, y = int(fxy[1:3]), int(fxy[3:6])
                if x == 1:
                    op["w"] = 0 if y == 0 else y - 128
                elif x == 2:
                    op["s"] = 0 if y == 0 else y - 128
                elif x == 7:
                    op["o"] = y
                return
            if fxy in tab_b:
                mnem, sc, rf, bw, units = tab_b[fxy]
                if "IA5" in units.upper():
                    raw = bits.read(bw)
                    if mnem in want and mnem not in vals:
                        text = raw.to_bytes(bw // 8, "big").decode("ascii", "replace").strip(" \x00")
                        if text:
                            vals[mnem] = text
                    return
                if not ("CODE" in units.upper() or "FLAG" in units.upper()):
                    o = op["o"]
                    bw = bw + op["w"] + ((10 * o + 2) // 3 if o > 0 else 0)
                    sc = sc + op["s"] + o
                    rf = rf * 10 ** o
                raw = bits.read(bw)
                if bw > 1 and raw == (1 << bw) - 1:
                    return
                if mnem in want and mnem not in vals:
                    vals[mnem] = (raw + rf) * 10.0 ** (-sc)
                return
            seq = tab_d[fxy][1]
            i = 0
            while i < len(seq):
                ch = seq[i]
                if ch in ("360001", "360002", "360003", "360004"):
                    rep = bits.read({"360001": 16, "360002": 8, "360003": 8, "360004": 1}[ch])
                    for _ in range(rep):
                        run(seq[i + 1])
                    i += 2
                else:
                    run(ch)
                    i += 1

        run(root)
        bits.p = start + nbytes * 8
        yield vals


def _std_atm(h: float) -> float:
    """ICAO standard atmosphere pressure (Pa) at pressure altitude h (m), written apart from the helper's."""
    if h <= 11000.0:
        return 101325.0 * (1.0 - 0.0065 * h / 288.15) ** (9.80665 / (287.05287 * 0.0065))
    p11 = 101325.0 * (1.0 - 0.0065 * 11000.0 / 288.15) ** (9.80665 / (287.05287 * 0.0065))
    if h <= 20000.0:
        return p11 * math.exp(-9.80665 * (h - 11000.0) / (287.05287 * 216.65))
    p20 = p11 * math.exp(-9.80665 * 9000.0 / (287.05287 * 216.65))
    return p20 * (1.0 + 0.001 * (h - 20000.0) / 216.65) ** (-9.80665 / (287.05287 * 0.001))


_ALT = ("FLVL", "PSAL", "HMSL", "FLVLST", "IALT")
_WANT = {"YEAR", "MNTH", "DAYS", "HOUR", "MINU", "SECO", "CLAT", "CLON", "CLATH", "CLONH", "PRLC",
         "TMDB", "QMAT", "WDIR", "WSPD", "QMWN", *_ALT}


def _expected(v: dict) -> dict | None:
    """The record the ingest's rules make of one report (None when it keeps none)."""
    if any(k not in v for k in ("YEAR", "MNTH", "DAYS", "HOUR", "MINU")):
        return None
    from datetime import datetime, timezone
    ep = datetime(int(round(v["YEAR"])), int(round(v["MNTH"])), int(round(v["DAYS"])), int(round(v["HOUR"])),
                  int(round(v["MINU"])), tzinfo=timezone.utc).timestamp() + float(v.get("SECO", 0.0))
    lat = v.get("CLAT", v.get("CLATH"))
    lon = v.get("CLON", v.get("CLONH"))
    if lat is None or lon is None or not -90.0 <= lat <= 90.0:
        return None
    p = None
    if "PRLC" in v and 10000.0 <= v["PRLC"] <= 105000.0:
        p = v["PRLC"]
    else:
        alt = next((v[k] for k in v if k in _ALT), None)  # the first altitude met in the report
        if alt is not None and -500.0 <= alt <= 20000.0:
            p = _std_atm(alt)
    if p is None or not 10000.0 <= p <= 105000.0:
        return None
    t = v.get("TMDB")
    t_ok = t is not None and v.get("QMAT", 0.0) <= 3.0 and 170.0 <= t <= 340.0
    w_ok = ("WDIR" in v and "WSPD" in v and v.get("QMWN", 0.0) <= 3.0
            and 0.0 <= v["WDIR"] <= 360.0 and 0.0 <= v["WSPD"] <= 160.0
            and not (v["WDIR"] == 0.0 and v["WSPD"] > 0.0))  # WMO 0 11 001: direction 0 is calm
    if not (t_ok or w_ok):
        return None
    while lon > 180.0:
        lon -= 360.0
    while lon < -180.0:
        lon += 360.0
    return {"epoch": ep, "lat": lat, "lon": lon, "p_pa": p, "T_k": t if t_ok else None,
            "u": -v["WSPD"] * math.sin(math.radians(v["WDIR"])) if w_ok else None}


# ------------------------------------------------------------------------------------------------------------------
# Without data
# ------------------------------------------------------------------------------------------------------------------
@needs_gcc
def test_the_helper_and_an_apart_standard_atmosphere_agree():
    lib = oi._compile_helper()
    for h, p in ((0.0, 101325.0), (9144.0, 30089.6), (11000.0, 22632.1), (12192.0, 18753.6)):
        assert lib.std_atm_pressure(h) == pytest.approx(_std_atm(h), rel=2e-5)
        assert lib.std_atm_pressure(h) == pytest.approx(p, rel=2e-4)


def test_the_raw_folder_gives_its_aircraft_dumps(tmp_path):
    for name in ("prepbufr.gdas.20250106.t00z.nr", "gdas.aircar.t00z.20250106.bufr",
                 "gdas.aircft.t00z.20250106.bufr", "gdas.t12z.aircar.tm00.bufr_d", "gdasupaobs.20250106.tar.gz"):
        (tmp_path / name).write_bytes(b"x")
    got = [p.name for p in oi.aircraft_dump_files(tmp_path)]
    assert got == ["gdas.aircar.t00z.20250106.bufr", "gdas.aircft.t00z.20250106.bufr", "gdas.t12z.aircar.tm00.bufr_d"]


def test_a_report_carried_twice_is_kept_once():
    rec = lambda ep, lat, lon, p, t: (ep, lat, lon, p, t)
    rows = [rec(0.0, 40.0, -80.0, 25000.0, 230.0),     # prepBUFR AIRCFT
            rec(30.0, 40.005, -80.01, 25100.0, 230.2),  # the same AMDAR from the dump, rounded otherwise
            rec(30.0, 40.005, -80.01, 25100.0, 235.0),  # another aircraft's temperature: kept
            rec(200.0, 40.0, -80.0, 25000.0, 230.0),    # three minutes on: kept
            rec(0.0, 40.0, -80.0, 30000.0, 230.0)]      # 50 hPa lower: kept
    d = {"epoch": np.array([r[0] for r in rows]), "lat": np.array([r[1] for r in rows], np.float32),
         "lon": np.array([r[2] for r in rows], np.float32), "p_pa": np.array([r[3] for r in rows], np.float32),
         "T_k": np.array([r[4] for r in rows], np.float32), "station": np.array(list("abcde"))}
    out, n = oi.dedup_aircraft(d)
    assert n == 1
    assert out["station"].tolist() == ["a", "c", "d", "e"]


def test_a_temperature_record_and_a_wind_record_of_one_report_become_one():
    """prepBUFR carries an aircraft report as a temperature record and a wind record: the first takes the wind."""
    nan = np.nan
    d = {"epoch": np.array([0.0, 0.0, 10.0]), "lat": np.array([-3.4, -3.4, -3.4], np.float32),
         "lon": np.array([-146.7, -146.7, -146.7], np.float32),
         "p_pa": np.array([21660.0, 21660.0, 21660.0], np.float32),
         "T_k": np.array([226.1, nan, nan], np.float32), "u": np.array([nan, 22.4, 30.0], np.float32),
         "v": np.array([nan, -38.8, 10.0], np.float32), "station": np.array(["ANZ2", "ANZ2", "X"])}
    out, n = oi.dedup_aircraft(d)
    assert n == 1                                   # the wind record merged; the third, another wind, kept
    assert out["T_k"][0] == pytest.approx(226.1) and out["u"][0] == pytest.approx(22.4)
    assert out["u"][1] == pytest.approx(30.0)


# ------------------------------------------------------------------------------------------------------------------
# On a real dump and a real prepBUFR
# ------------------------------------------------------------------------------------------------------------------
@needs_gcc
@pytest.mark.skipif(not DUMP, reason="set WOOF_RDA_TEST_AIRCRAFT_DUMP to a GDAS aircar or aircft dump")
def test_every_report_of_the_dump_is_read():
    path = Path(DUMP)
    _, tab_b, tab_d = oi.extract_dx_tables(path)
    heads = _header_counts(path, tab_d)
    _, st = oi.decode_aircraft_dump(oi._compile_helper(), path, *WIDE)
    assert st["align_mismatches"] == 0
    got = {m: t["reports"] for m, t in st["types"].items() if t["reports"]}
    assert got == {m: n for m, n in heads.items() if m.startswith("NC004")}
    assert sum(got.values()) > 0


@needs_gcc
@pytest.mark.skipif(not DUMP, reason="set WOOF_RDA_TEST_AIRCRAFT_DUMP to a GDAS aircar or aircft dump")
def test_the_records_match_an_independent_walk():
    path = Path(DUMP)
    _, tab_b, tab_d = oi.extract_dx_tables(path)
    name = {f: m for f, (m, _) in tab_d.items()}
    got, _ = oi.decode_aircraft_dump(oi._compile_helper(), path, *WIDE)
    by_second = collections.defaultdict(list)
    for i, ep in enumerate(got["epoch"]):
        by_second[int(round(float(ep)))].append(i)
    per_type = collections.Counter()
    checked = 0
    for cat, nsub, descs, data in _messages(path.read_bytes()):
        root = descs[1] if len(descs) > 1 else ""
        mnem = name.get(root, "")
        if cat == 11 or not mnem.startswith("NC004") or per_type[mnem] >= 20:
            continue
        per_type[mnem] += 1
        for v in _walk(data, nsub, root, tab_b, tab_d, _WANT):
            want = _expected(v)
            if want is None:
                continue
            hits = [i for i in by_second.get(int(round(want["epoch"])), [])
                    if abs(float(got["lat"][i]) - want["lat"]) < 1e-3 and abs(float(got["lon"][i]) - want["lon"]) < 1e-3
                    and abs(float(got["p_pa"][i]) - want["p_pa"]) <= 1e-4 * want["p_pa"] + 1.0
                    and (want["T_k"] is None or abs(float(got["T_k"][i]) - want["T_k"]) < 1e-3)
                    and (want["u"] is None or abs(float(got["u"][i]) - want["u"]) < 1e-3)]
            assert hits, f"{mnem}: no record for {want}"
            checked += 1
    assert checked > 0


@needs_gcc
@pytest.mark.skipif(not PREPBUFR, reason="set WOOF_RDA_TEST_PREPBUFR to a GDAS prepbufr .nr")
def test_every_prepbufr_report_of_the_read_types_is_decoded():
    path = Path(PREPBUFR)
    _, _, tab_d = oi.extract_dx_tables(path)
    heads = _header_counts(path, tab_d)
    _, st = oi.decode_prepbufr(oi._compile_helper(), path, *WIDE)
    assert st["align_mismatches"] == 0
    assert st["subsets_decoded"] == sum(heads.get(m, 0) for m in ("ADPUPA", "AIRCFT", "AIRCAR", "ADPSFC", "SFCSHP",
                                                                 "SATWND"))
