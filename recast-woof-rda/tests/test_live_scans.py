"""The live order reads whole scans: the one running at the analysis time and the ones before it, put together from their parts."""
from __future__ import annotations

import bz2
import datetime as dt
import struct
import time

import netCDF4 as nc
import numpy as np
import pytest

from test_level2_from_document import beam
from woof_rda.obs import build_cycle_obs as B

TILTS = [0.5, 0.9, 1.3, 1.8, 2.4, 3.1, 4.0, 5.1, 6.4, 8.0, 10.0, 12.5, 15.6, 19.5]


def parts(start, step_s=6.0):
    """One volume as the live bucket cuts it: a head, then four parts a tilt, 90 beams each, 336 s in all."""
    day, ms = int(start // 86400) + 1, (start % 86400) * 1000
    out = [(start, "S", b"AR2V0006.001" + struct.pack(">II", day, 0) + b"KTLX")]
    for i in range(4 * len(TILTS)):
        t = start + i * step_s
        raw = bz2.compress(b"".join(beam(90.0 * (i % 4) + a + 0.5, TILTS[i // 4], i // 4 + 1, int(ms + 1000 * i * step_s) + 40 * a, day, CODES)
                                    for a in range(90)))
        out.append((t + step_s, "E" if i == 4 * len(TILTS) - 1 else "I", struct.pack(">i", len(raw)) + raw))
    return out


class Bucket:
    """The live bucket at ``now``: what was published later is not there yet."""

    def __init__(self, site, volumes, now):
        self.files = {}
        for number, start in volumes.items():
            for n, (t, kind, raw) in enumerate(parts(start), 1):
                if t <= now:
                    self.files[f"{site}/{number}/{dt.datetime.fromtimestamp(start, dt.timezone.utc):%Y%m%d-%H%M%S}-{n:03d}-{kind}"] = (t, raw)

    def get(self, url, timeout=None, params=None):
        import urllib.parse as up
        q = up.parse_qs(up.urlparse(url).query)
        ns = 'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'
        if "prefix" not in q:
            body = self.files[url.split(".com/", 1)[1]][1]
        elif "delimiter" in q:
            body = f"<R {ns}>" + "".join(f"<CommonPrefixes><Prefix>{p}/</Prefix></CommonPrefixes>" for p in sorted({k.rsplit('/', 1)[0] for k in self.files})) + "</R>"
        else:
            body = f"<R {ns}>" + "".join(
                f"<Contents><Key>{k}</Key><LastModified>{dt.datetime.fromtimestamp(t, dt.timezone.utc):%Y-%m-%dT%H:%M:%S.000Z}</LastModified><Size>{len(raw)}</Size></Contents>"
                for k, (t, raw) in self.files.items() if k.startswith(q["prefix"][0])) + "</R>"
        raw = body if isinstance(body, bytes) else body.encode()
        return type("R", (), {"content": raw, "raise_for_status": lambda self: None})()


def test_a_live_order_holds_the_whole_scan_before_the_analysis_time(tmp_path, monkeypatch):
    now = time.time()
    t0 = dt.datetime.fromtimestamp(now - 400.0, dt.timezone.utc)                   # an order for "now" is set back to the quarter hour
    volumes = {998: now - 5 * 86400, 999: now - 1150.0, 1: now - 800.0, 2: now - 450.0, 3: now - 100.0}
    bucket = Bucket("KTLX", volumes, now)
    monkeypatch.setattr(B, "make_session", lambda **kw: bucket)
    monkeypatch.setattr(B, "find_covering_radars_for_box", lambda *a, **k: [("KTLX", 10.0, 35.333, -97.278, 370.0)])
    monkeypatch.setattr(B, "fetch_and_build_surface_obs", lambda *a, **k: {})
    rec = B.collect_live_cycle_obs(t0, (-98.6, -96.4, 34.4, 36.2), tmp_path, window_min=15, cadence_min=15, chunk_duration_sec=0.0)
    # the numbers go round from 999 to 1; the old 998 stays out, and so does number 3, begun five minutes after the analysis time
    assert rec["scans"] == 3 and not rec["left_out"]
    (folder,) = [p for p in tmp_path.iterdir() if p.name.startswith("w15_")]
    with nc.Dataset(folder / "radar_z.nc4") as ds:
        m = ds["MetaData"]
        t, h, clear = (np.asarray(m[k][:], float) for k in ("dateTime", "height", "isClearAir"))
    last = (clear == 0) & (t > t0.timestamp() - 420.0) & (t <= t0.timestamp() + 60.0)
    assert h[last].min() < 1500.0 and h[last].max() > 12000.0


CODES = [146] * 400


def order(tmp_path, monkeypatch, now, t0, volumes, window_min=15):
    bucket = Bucket("KTLX", volumes, now)
    monkeypatch.setattr(B, "make_session", lambda **kw: bucket)
    monkeypatch.setattr(B, "find_covering_radars_for_box", lambda *a, **k: [("KTLX", 10.0, 35.333, -97.278, 370.0), ("KFDR", 90.0, 34.36, -98.98, 386.0)])
    monkeypatch.setattr(B, "fetch_and_build_surface_obs", lambda *a, **k: {})
    return B.collect_live_cycle_obs(dt.datetime.fromtimestamp(t0, dt.timezone.utc), (-98.6, -96.4, 34.4, 36.2), tmp_path, window_min=window_min,
                                    cadence_min=15, chunk_duration_sec=0.0)


def test_a_live_order_begun_late_brings_no_report_after_the_analysis_time(tmp_path, monkeypatch, capsys):
    """Begun 7.5 minutes after 17:45Z, every radar report once stood 2.7 to 9.4 minutes after the analysis time, where no analysis reads
    it, and the receipt counted them all."""
    monkeypatch.setitem(globals(), "CODES", [146] * 150 + [0] * 250)               # echo to 40 km, nothing beyond
    now = float(int(time.time()))
    t0 = now - 450.0
    rec = order(tmp_path, monkeypatch, now, t0, {n: now - 100.0 - 350.0 * (9 - n) for n in range(3, 10)})
    (folder,) = [p for p in tmp_path.iterdir() if p.name.startswith("w15_")]
    counts = rec["radar_windows"][folder.name]["counts"]
    with nc.Dataset(folder / "radar_z.nc4") as ds:
        t, clear = np.asarray(ds["MetaData"]["dateTime"][:], float) - t0, np.asarray(ds["MetaData"]["isClearAir"][:])
    assert counts["radar_z"] == t.size and t.max() <= 0.0 and t.min() >= -900.0
    slots = [int(((np.abs(t + 60.0 * m) <= 150.0) & (clear == 0)).sum()) for m in (15, 10, 5, 0)]
    assert min(slots) > 100, slots                                                 # each of the four times of the 4D-Var has its echo
    assert (np.abs(t[clear == 1]) <= 150.0).all() and (clear == 1).any()
    assert [r["file"] for r in rec["left_out"]] == ["all live scans of KFDR"] and "KFDR" in capsys.readouterr().err


def test_a_live_order_with_nothing_inside_its_window_stops_in_plain_words(tmp_path, monkeypatch):
    now = float(int(time.time()))
    with pytest.raises(FileNotFoundError, match="no radar report lies between"):
        order(tmp_path, monkeypatch, now, now - 3000.0, {7: now - 450.0, 8: now - 100.0})
