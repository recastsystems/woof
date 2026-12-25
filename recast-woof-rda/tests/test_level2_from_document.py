"""The Level II reader against a beam laid out byte by byte from the public document (2620002Y, tables XVII-A, B, E and H), not with the
reader's own layout, and against a file zipped as the archive's files of before June 2016 are."""
from __future__ import annotations

import bz2
import gzip
import struct

import numpy as np
import pytest

from woof_rda.obs import level2_decoder as L2


def put(buf, at, fmt, value):
    raw = struct.pack(">" + fmt, value)
    buf[at:at + len(raw)] = raw


def beam(az, el, tilt, ms, day, codes, bits=8, scale=2.0, offset=66.0):
    n = len(codes) * bits // 8
    b = bytearray(28 + 68 + 44 + 28 + 28 + n)
    put(b, 12, "H", (len(b) - 12) // 2); b[15] = 31                                   # size in halfwords, type
    h = 28                                                                             # head of the beam, table XVII-A
    b[h:h + 4] = b"KTLX"; put(b, h + 4, "I", ms); put(b, h + 8, "H", day); put(b, h + 10, "H", 7); put(b, h + 12, "f", az)
    b[h + 20] = 1; b[h + 21] = 3; b[h + 22] = tilt; b[h + 23] = 9; put(b, h + 24, "f", el); put(b, h + 30, "H", 4)
    vol, rad, ref = 68, 112, 140
    for i, p in enumerate((vol, 0, rad, ref)):
        put(b, h + 32 + 4 * i, "I", p)
    v = h + vol
    b[v:v + 4] = b"RVOL"; put(b, v + 8, "f", 35.25); put(b, v + 12, "f", -97.5); put(b, v + 16, "h", 370); put(b, v + 18, "H", 20); put(b, v + 40, "H", 212)
    r = h + rad
    b[r:r + 4] = b"RRAD"; put(b, r + 6, "H", 4660); put(b, r + 16, "H", 2650)
    d = h + ref
    b[d:d + 4] = b"DREF"; put(b, d + 8, "H", len(codes)); put(b, d + 10, "H", 2125); put(b, d + 12, "H", 250); b[d + 19] = bits
    put(b, d + 20, "f", scale); put(b, d + 24, "f", offset)
    b[d + 28:d + 28 + n] = np.asarray(codes, ">u2" if bits == 16 else "u1").tobytes()
    return bytes(b)


def volume(beams):
    rec = bz2.compress(b"".join(beams))
    return b"AR2V0006.001" + struct.pack(">II", 20162, 0) + b"KTLX" + struct.pack(">i", -len(rec)) + rec


def check(raw):
    dec = L2.decode_nexrad_bytes(raw, moments=("REF",), whole=True)
    assert (dec.icao, dec.vcp, dec.site_lat, dec.site_lon, dec.site_alt_m) == ("KTLX", 212, 35.25, -97.5, 390.0)
    (sw,) = dec.sweeps
    assert sw.elev_num == 5 and sw.az_deg.tolist() == [10.5, 200.25] and sw.el_deg.tolist() == [0.5, 0.75]
    np.testing.assert_allclose(sw.nyquist_ms, 26.5)
    assert sw.timestamps_utc.tolist() == [20161 * 86400.0 + 61.25, 20161 * 86400.0 + 60.0]
    ref = sw.moments["REF"]
    np.testing.assert_array_equal(ref.data[1], np.float32([np.nan, np.nan, -32.0, 94.5]))
    assert ref.range_folded[1].tolist() == [False, True, False, False] and (ref.first_gate_m, ref.gate_step_m) == (2125.0, 250.0)


BEAMS = [beam(200.25, 0.75, 5, 60000, 20162, [0, 1, 2, 255]), beam(10.5, 0.5, 5, 61250, 20162, [66, 86, 106, 126])]


def test_every_number_stands_where_the_document_puts_it():
    check(volume(BEAMS))


def test_a_file_zipped_as_a_whole_reads_like_the_plain_one():
    check(gzip.compress(volume(BEAMS)))


def test_a_zipped_file_that_is_cut_raises():
    raw = gzip.compress(volume(BEAMS))
    with pytest.raises(EOFError):
        L2.decode_nexrad_bytes(raw[:len(raw) // 2], moments=("REF",), whole=True)


def test_noise_holds_no_beams():
    """Random bytes, as a zipped or damaged file looks to the reader: 31 of 35 zipped files of 6 May 2015 gave 1 to 8 false beams."""
    rng = np.random.default_rng(5)
    for _ in range(40):
        assert L2.decode_nexrad_bytes(b"AR2V0006." + b"0" * 15 + rng.bytes(3_000_000)).n_radials_total == 0


def test_a_damaged_record_in_the_middle_is_named_and_not_dropped():
    recs = [bz2.compress(beam(float(a), 0.5, 1, 1000 + a, 20162, [66, 86])) for a in range(4)]
    parts = [struct.pack(">i", len(r)) + r for r in recs]
    good = b"AR2V0006.001" + struct.pack(">II", 20162, 0) + b"KTLX"
    assert L2.decode_nexrad_bytes(good + b"".join(parts), whole=True).n_radials_total == 4
    broken = parts[1][:4] + b"\xff" + parts[1][5:]
    with pytest.raises(ValueError, match="record 2 is damaged"):
        L2.decode_nexrad_bytes(good + parts[0] + broken + parts[2] + parts[3], whole=True)
    assert L2.decode_nexrad_bytes(good + b"".join(parts) + b"\0" * 64, whole=True).n_radials_total == 4      # zeros at the end are filling
