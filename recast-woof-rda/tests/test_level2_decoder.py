"""The Level II reader against radials built here from the interface control documents' layout.

No network: every byte below is assembled field by field (message 31 header, VOL, RAD and a REF
moment block), so a misread offset or scale shows up as a wrong number, not a skipped test.
"""
from __future__ import annotations

import bz2
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from woof_rda.obs import level2_decoder as L2

ICAO = b"KTLX"


def _radial(az: float, elev_num: int, el: float, ms: int, mjd: int, ref_codes: list[int],
            nyquist_cms: int = 2650, first_m: int = 2125, step_m: int = 250) -> bytes:
    vol = struct.pack(">c3sHBBffhHfffffHH", b"R", b"VOL", 44, 1, 0, 35.3333, -97.2778, 370, 20,
                      0.0, 0.0, 0.0, 0.0, 0.0, 212, 0)
    rad = struct.pack(">c3sHhffh", b"R", b"RAD", 28, 4660, 0.0, 0.0, nyquist_cms) + b"\0" * 10
    gates = bytes(ref_codes)
    ref = struct.pack(">c3sIHhHhhBBff", b"D", b"REF", 0, len(ref_codes), first_m, step_m, 0, 0, 0, 8,
                      2.0, 66.0) + gates
    nblocks = 3
    head_len = L2._MSG31_HEADER.size + 4 * nblocks
    p_vol = head_len
    p_rad = p_vol + len(vol)
    p_ref = p_rad + len(rad)
    header = L2._MSG31_HEADER.pack(ICAO, ms, mjd, 1, az, 0, 0, 0, 2, 1, elev_num, 1, el, 0, 0, nblocks)
    body = header + struct.pack(">3I", p_vol, p_rad, p_ref) + vol + rad + ref
    size_halfwords = (L2.MESSAGE_HEADER_BYTES + len(body) + 1) // 2
    body += b"\0" * (size_halfwords * 2 - L2.MESSAGE_HEADER_BYTES - len(body))
    msg_header = struct.pack(">HBBHHIHH", size_halfwords, 0, 31, 0, mjd, ms, 1, 1)
    return b"\0" * L2.CHANNEL_HEADER_BYTES + msg_header + body


def _volume(radials: list[bytes]) -> bytes:
    # one metadata-like frame (type 2, fixed 2,432 bytes) before the radials, as a real volume has
    frame = b"\0" * 12 + struct.pack(">HBBHHIHH", 30, 0, 2, 0, 0, 0, 1, 1)
    frame += b"\0" * (L2.FRAME_BYTES - len(frame))
    record = bz2.compress(frame + b"".join(radials))
    header = b"AR2V0006.001" + struct.pack(">II", 20162, 0) + ICAO
    return header + struct.pack(">i", len(record)) + record


def test_header_layout_sizes_match_the_documents():
    assert L2._MSG31_HEADER.size == 32
    assert L2._VOL_BLOCK.size == 44
    assert L2._MOMENT_BLOCK.size == 28


def test_decodes_values_geometry_time_and_order():
    mjd = 20162   # the radial's date: (mjd - 1) whole days after 1970-01-01
    ms = 18 * 3600 * 1000 + 500
    # radials out of azimuth order on purpose; codes 0 (below threshold) and 1 (range folded)
    rads = [_radial(181.0, 1, 0.5, ms, mjd, [0, 1, 66, 166]),
            _radial(1.0, 1, 0.5, ms + 10, mjd, [86, 86, 86, 86]),
            _radial(2.0, 2, 1.5, ms + 20, mjd, [126, 2, 3, 4])]
    dec = L2.decode_nexrad_bytes(_volume(rads), moments=("REF",))
    assert dec.icao == "KTLX" and dec.vcp == 212
    assert dec.site_lat == pytest.approx(35.3333, abs=1e-4) and dec.site_alt_m == 390.0   # height + feedhorn
    assert [sw.elev_num for sw in dec.sweeps] == [1, 2] and dec.n_radials_total == 3
    sw = dec.sweeps[0]
    assert list(sw.az_deg) == [1.0, 181.0]                       # azimuth order
    ref = sw.moments["REF"]
    assert ref.first_gate_m == 2125.0 and ref.gate_step_m == 250.0
    np.testing.assert_array_equal(ref.data[0], np.float32([10.0, 10.0, 10.0, 10.0]))   # (86 - 66) / 2
    assert np.isnan(ref.data[1, 0]) and np.isnan(ref.data[1, 1])
    assert ref.range_folded[1].tolist() == [False, True, False, False]
    assert ref.data[1, 2] == 0.0 and ref.data[1, 3] == 50.0
    assert float(sw.nyquist_ms[0]) == pytest.approx(26.5)
    epoch = (mjd - 1) * 86400.0 + 18 * 3600 + 0.5
    assert dec.min_timestamp_utc == pytest.approx(epoch) and dec.max_timestamp_utc == pytest.approx(epoch + 0.02)


def test_chunk_framings_read_alike():
    mjd, ms = 20162, 1000
    radials = b"".join(_radial(float(a), 3, 2.4, ms + a, mjd, [100, 110]) for a in range(5))
    bare = bz2.compress(radials)
    for raw in (bare, struct.pack(">i", len(bare)) + bare, radials):
        dec = L2.decode_nexrad_bytes(raw, moments=("REF",), fallback_icao="ktlx")
        assert dec.n_radials_total == 5 and dec.sweeps[0].moments["REF"].data.shape == (5, 2)


def test_cut_off_chunk_keeps_whole_radials():
    radials = [_radial(float(a), 1, 0.5, 1000 + a, 20162, [100] * 8) for a in range(4)]
    raw = b"".join(radials)
    dec = L2.decode_nexrad_bytes(raw[: len(raw) - 7], moments=("REF",))
    assert dec.n_radials_total == 3


def test_empty_input_is_empty():
    dec = L2.decode_nexrad_bytes(b"", fallback_icao="KTLX")
    assert dec.n_radials_total == 0 and dec.sweeps == [] and dec.max_timestamp_utc == 0.0


@pytest.mark.skipif(not os.environ.get("WOOF_RDA_TEST_LEVEL2"), reason="set WOOF_RDA_TEST_LEVEL2 to a volume file")
def test_a_real_volume():
    dec = L2.decode_nexrad_file(Path(os.environ["WOOF_RDA_TEST_LEVEL2"]))
    assert dec.n_radials_total > 1000 and len(dec.sweeps) >= 5
    for sw in dec.sweeps:
        assert np.all(np.diff(sw.az_deg) >= 0)
        assert np.all(np.isfinite(sw.timestamps_utc))
