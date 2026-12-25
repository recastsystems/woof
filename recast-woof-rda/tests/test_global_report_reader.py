"""The global engine's reader takes the reports it should, once each, and says so when a file is cut short.

THE BREAKAGE THIS PREVENTS (WOOF-RDA 1.2.11, real files):
- Meteosat winds of low confidence: 88,232 of the 200,085 satellite winds of 31 Mar 2023 09-15 UTC; at 11-13 UTC 6.3 m/s off the GFS
  analysis where the others are 3.6 off.
- Files up to 2014 keep a surface report in PRSLEVEL: every one was written twice (1979: 39,158 rows of 19,579 reports).
- Half a file was read as a whole one, without its surface stations and without a word.
- Values NOAA refused in the prepBUFR came back from the aircraft dump.
- A withheld satellite wind had a used one 35 km away, and a buoy of NDBC's text counted a second time beside the prepBUFR.

The files here are written by this test: messages of BUFR edition 3 with a small dictionary of the prepBUFR's own names.
"""
from __future__ import annotations

import shutil
import struct
from datetime import datetime, timezone

import numpy as np
import pytest

oi = pytest.importorskip("woof_rda.engines.global_4dvar.obs_ingest")
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="the ingest's helper is compiled with gcc")

T0 = datetime(2023, 3, 31, 12, tzinfo=timezone.utc).timestamp()
# name: (scale, reference, bits, unit)
ELEMENTS = {
    "SID": (0, 0, 64, "CCITT IA5"), "XOB": (2, -18000, 16, "DEG E"), "YOB": (2, -9000, 15, "DEG N"), "DHR": (3, -24000, 16, "HOURS"),
    "ELV": (0, -1000, 17, "METER"), "TYP": (0, 0, 10, "CODE TABLE"), "POB": (1, 0, 14, "MB"), "PQM": (0, 0, 5, "CODE TABLE"),
    "TOB": (1, -2732, 14, "DEG C"), "TQM": (0, 0, 5, "CODE TABLE"), "TPC": (0, 0, 5, "CODE TABLE"), "UOB": (1, -4096, 13, "M/S"),
    "VOB": (1, -4096, 13, "M/S"), "WQM": (0, 0, 5, "CODE TABLE"), "QIFY": (0, 0, 8, "PERCENT"), "QIFN": (0, 0, 8, "PERCENT"),
    "YEAR": (0, 0, 12, "YEAR"), "MNTH": (0, 0, 4, "MONTH"), "DAYS": (0, 0, 6, "DAY"), "HOUR": (0, 0, 5, "HOUR"), "MINU": (0, 0, 6, "MINUTE"),
    "CLAT": (2, -9000, 15, "DEG N"), "CLON": (2, -18000, 16, "DEG E"), "ACRN": (0, 0, 64, "CCITT IA5"), "PRLC": (-1, 0, 14, "PASCALS"),
    "TMDB": (1, 0, 12, "KELVIN"), "QMAT": (0, 0, 4, "CODE TABLE"), "WDIR": (0, 0, 9, "DEGREES TRUE"), "WSPD": (1, 0, 12, "M/S"),
    "QMWN": (0, 0, 4, "CODE TABLE"), "SAID": (0, 0, 10, "CODE TABLE"), "SECO": (0, 0, 6, "SECOND"), "CLATH": (5, -9000000, 25, "DEG N"),
    "CLONH": (5, -18000000, 26, "DEG E"), "QFRO": (0, 0, 16, "FLAG TABLE"), "HEIT": (0, 0, 17, "METER"), "ARFR": (3, 0, 19, "N-UNITS")}
EVENTS = ("P__EVENT", "T__EVENT", "W__EVENT")
SEQUENCES = {
    "P__EVENT": ("POB", "PQM"), "T__EVENT": ("TOB", "TQM", "TPC"), "W__EVENT": ("UOB", "VOB", "WQM"),
    "HEADR": ("SID", "XOB", "YOB", "DHR", "ELV", "TYP"), "PRSLEVEL": EVENTS,
    "AIRCFT": ("HEADR", "PRSLEVEL"), "SATWND": ("HEADR", "PRSLEVEL", "QIFY", "QIFN"), "ADPSFC": ("HEADR", *EVENTS), "SFCSHP": ("HEADR", *EVENTS),
    "NC004004": ("YEAR", "MNTH", "DAYS", "HOUR", "MINU", "CLAT", "CLON", "ACRN", "PRLC", "TMDB", "QMAT", "WDIR", "WSPD", "QMWN"),
    "ROSEQ3": ("HEIT", "ARFR"),
    "NC003010": ("YEAR", "MNTH", "DAYS", "HOUR", "MINU", "SECO", "SAID", "QFRO", "CLATH", "CLONH", "ROSEQ3")}
OLD = {**SEQUENCES, "ADPSFC": ("HEADR", "PRSLEVEL")}          # a dictionary up to 2014


def _tables(sequences):
    fxy = {n: f"0{(100 + i) // 256:02d}{(100 + i) % 256:03d}" for i, n in enumerate(ELEMENTS)}
    fxy.update({n: f"348{i + 1:03d}" for i, n in enumerate(sequences)})
    return ({}, {fxy[n]: (n, *e) for n, e in ELEMENTS.items()}, {fxy[n]: (n, [fxy[c] for c in seq]) for n, seq in sequences.items()}), fxy


def _bits(name, values, sequences):
    if name in sequences:
        return "".join(_bits(c, values, sequences) for c in sequences[name])
    scale, ref, width, unit = ELEMENTS[name]
    v = values.get(name)
    if "IA5" in unit:
        return "".join(f"{b:08b}" for b in str(v or "").ljust(width // 8).encode())
    return "1" * width if v is None else f"{round(v * 10.0 ** scale) - ref:0{width}b}"


def _message(kind, reports, sequences=SEQUENCES):
    """One message: each report behind its byte count, which holds 9 to 16 bits more than the data, as NCEP writes it."""
    body = ""
    for r in reports:
        b = _bits(kind, r, sequences)
        size = (16 + len(b) + 9 + 7) // 8
        body += f"{size:016b}" + b + "0" * (size * 8 - 16 - len(b))
    data = int(body, 2).to_bytes(len(body) // 8, "big")
    root = int(_tables(sequences)[1][kind][3:])
    s1 = bytes([0, 0, 18, 0, 0, 7, 0, 0, 1, 0, 0, 0, 23, 3, 31, 12, 0, 0])
    s3 = bytes([0, 0, 12, 0]) + struct.pack(">H", len(reports)) + bytes([128, 0, 0]) + struct.pack(">H", (3 << 14) | (48 << 8) | root) + b"\0"
    s4 = (len(data) + 4).to_bytes(3, "big") + b"\0" + data
    n = 8 + len(s1) + len(s3) + len(s4) + 4
    return b"BUFR" + n.to_bytes(3, "big") + b"\3" + s1 + s3 + s4 + b"7777"


@pytest.fixture
def tables(monkeypatch):
    def use(sequences=SEQUENCES):
        monkeypatch.setattr(oi, "extract_dx_tables", lambda path: _tables(sequences)[0])
        return oi._compile_helper()
    return use


def _wind(typ, qify, qifn=None, lon=5.0, lat=10.0):
    return dict(SID="S", XOB=lon, YOB=lat, DHR=0.5, TYP=typ, POB=300.0, PQM=2, UOB=20.0, VOB=1.0, WQM=2, QIFY=qify, QIFN=qifn)


SURFACE = dict(SID="72295", XOB=-118.4, YOB=33.9, DHR=0.1, ELV=30, TYP=181, POB=1012.0, PQM=1, TOB=15.0, TQM=1, TPC=1)


def test_a_satellite_wind_needs_the_confidence_its_producer_asks_for(tables, tmp_path):
    lib = tables()
    rows = [_wind(254, 55), _wind(254, 79), _wind(254, 80), _wind(243, 90), _wind(250, 91, 77), _wind(257, 62, 55), _wind(257, 58, 90),
            _wind(245, None), _wind(253, None, 40)]
    f = tmp_path / "prepbufr"
    f.write_bytes(_message("SATWND", rows))
    by, st = oi.decode_prepbufr(lib, f, T0 - 3600, T0 + 3600)
    assert len(by[3]["u"]) == 5                                      # 254 of 80, 243, 250, 257 of 62, 245 without a number
    assert st["satellite_winds_of_low_confidence_left_out"] == 4 and st["records"] == 5
    assert oi.decode_prepbufr(lib, f, T0 - 3600, T0 + 3600)[1]["satellite_winds_of_low_confidence_left_out"] == 4      # each file counts anew


@pytest.mark.parametrize("sequences", [SEQUENCES, OLD], ids=["today", "up to 2014"])
def test_a_surface_report_is_one_row_in_both_dictionaries(tables, tmp_path, sequences):
    f = tmp_path / "prepbufr"
    f.write_bytes(_message("ADPSFC", [SURFACE, {**SURFACE, "SID": "72290"}], sequences))
    by, st = oi.decode_prepbufr(tables(sequences), f, T0 - 3600, T0 + 3600)
    assert by[2]["station"].tolist() == ["72295", "72290"] and st["align_mismatches"] == 0
    assert by[2]["T_k"] == pytest.approx([288.15, 288.15])


@pytest.mark.parametrize("read,kind,row", [
    ("decode_prepbufr", "ADPSFC", SURFACE),
    ("decode_aircraft_dump", "NC004004", dict(YEAR=2023, MNTH=3, DAYS=31, HOUR=12, MINU=5, CLAT=40.0, CLON=-80.0, ACRN="N1", PRLC=25000, TMDB=230.0)),
    ("decode_gpsro", "NC003010", dict(YEAR=2023, MNTH=3, DAYS=31, HOUR=12, MINU=5, SECO=1, SAID=750, CLATH=1.0, CLONH=2.0, HEIT=5000, ARFR=170.0))])
def test_a_file_cut_short_stops_with_its_name(tables, tmp_path, read, kind, row):
    lib, msg = tables(), _message(kind, [row])
    f = tmp_path / "file.bufr"
    f.write_bytes(msg + msg + b"\n")
    got = getattr(oi, read)(lib, f, T0 - 3600, T0 + 3600)[0]
    assert len((got[2] if read == "decode_prepbufr" else got)["lat"]) == 2
    for keep in range(len(msg) + 1, 2 * len(msg)):
        f.write_bytes((msg + msg)[:keep])
        with pytest.raises(RuntimeError, match="file.bufr is cut short"):
            getattr(oi, read)(lib, f, T0 - 3600, T0 + 3600)


def test_a_report_that_does_not_fit_the_dictionary_is_left_out(tables, tmp_path):
    f = tmp_path / "prepbufr"
    f.write_bytes(_message("AIRCFT", [{**SURFACE, "TYP": 131}]) + _message("AIRCFT", [{**SURFACE, "TYP": 131}],
                                                                        {**SEQUENCES, "HEADR": SEQUENCES["HEADR"] + ("DHR", "DHR")}))
    by, st = oi.decode_prepbufr(tables(), f, T0 - 3600, T0 + 3600)
    assert len(by[1]["lat"]) == 1 and st["align_mismatches"] == 1


def _dump(minute, t, spd, **o):
    return {**dict(YEAR=2023, MNTH=3, DAYS=31, HOUR=12, MINU=minute, CLAT=40.0, CLON=-80.0, ACRN="N1", PRLC=25000, TMDB=t, WDIR=270, WSPD=spd), **o}


def test_the_whole_reader(tables, tmp_path):
    """Aircraft values NOAA refused stay out, a buoy counts once, satellite winds are withheld by boxes."""
    tables()
    raw = tmp_path / "raw"
    raw.mkdir()
    air = dict(SID="A", XOB=-80.0, YOB=40.0, POB=250.0, PQM=2)
    prep = [dict(air, DHR=0.1, TYP=131, TOB=-43.2, TQM=13, TPC=1),                     # 12:06, temperature refused
            dict(air, DHR=0.1, TYP=231, UOB=30.0, VOB=0.0, WQM=2),                     # its wind taken
            dict(air, DHR=0.3, TYP=131, TOB=-43.2, TQM=2, TPC=1),                      # 12:18, temperature taken
            dict(air, DHR=0.3, TYP=231, UOB=30.0, VOB=0.0, WQM=13),                    # its wind refused
            dict(air, DHR=0.5, TYP=231, UOB=30.0, VOB=0.0, WQM=13)]                    # 12:30, only a wind, refused
    dump = [_dump(6, 230.0, 30.0), _dump(18, 230.0, 30.0), _dump(30, None, 30.0), _dump(42, 230.0, 30.0)]
    buoy = dict(XOB=-122.4, YOB=37.8, DHR=-0.1, ELV=0, POB=1012.0, PQM=2)
    winds = [_wind(250, 90, lon=lo, lat=la) for lo in np.arange(-30.0, 30.0, 0.5) for la in np.arange(-5.0, 5.0, 0.5)]
    (raw / "prepbufr.nr").write_bytes(
        _message("AIRCFT", prep) + _message("SFCSHP", [dict(buoy, SID="46026", TYP=180, TOB=12.0, TQM=2, TPC=1),
                                                       dict(buoy, SID="46012", TYP=180, PQM=9, TOB=12.0, TQM=9, TPC=1)])
        + _message("ADPSFC", [dict(SURFACE, SID="44013")]) + b"".join(_message("SATWND", winds[i:i + 50]) for i in range(0, len(winds), 50)))
    (raw / "gdas.aircar.t12z.20230331.bufr").write_bytes(_message("NC004004", dump))
    line = "{} 37.750 -122.400 2023 03 31 11 50 270 5.0 6.0 MM MM MM MM 1012.0 MM 12.0 MM 9.0 MM MM\n"
    (raw / "ndbc_latest.txt").write_text("".join(line.format(s) for s in ("46026", "46012", "44013", "46099")))
    man = oi.ingest_global_obs(raw, tmp_path / "out", "2023-03-31T11:00:00Z", "2023-03-31T13:00:00Z")

    a = np.load(tmp_path / "out" / "global_aircraft.npz")
    minute = np.round((a["epoch"] - T0) / 60).astype(int)
    assert sorted(zip(minute, np.isfinite(a["T_k"]), np.isfinite(a["u"]))) == [(6, False, True), (18, True, False), (42, True, True)]
    assert man["sources"]["gdas.aircar.t12z.20230331.bufr"]["refused_by_noaa_left_out"] == {"temperatures": 1, "winds": 2}

    s = np.load(tmp_path / "out" / "global_sfc.npz")
    # 46026 is in both files, 46012 was refused by NOAA; 44013 is a land station of the same number elsewhere
    assert sorted(s["station"].tolist()) == ["44013", "44013", "46026", "46099"]
    assert man["sources"]["ndbc_latest.txt"]["also_in_the_prepbufr_left_out"] == 2

    w = np.load(tmp_path / "out" / "global_satwnd.npz")
    box = np.stack([np.floor(w["lat"] / 2), np.floor(w["lon"] / 2)], 1)
    for b in np.unique(box, axis=0):
        assert len(np.unique(w["split_withheld"][(box == b).all(1)])) == 1        # one side a box
    assert 0.1 < w["split_withheld"].mean() < 0.4
