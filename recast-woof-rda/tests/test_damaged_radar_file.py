"""A damaged radar file costs its own reports: it is fetched again, and one that stays damaged is named and left out."""
from __future__ import annotations

import bz2
import datetime as dt
import json

import numpy as np
import pytest

from woof_rda.obs import build_cycle_obs as b
from woof_rda.obs import level2_decoder as L2


def volume(records=4):
    body = [bz2.compress(np.random.default_rng(i).bytes(2432 * 3)) for i in range(records)]
    return b"AR2V0006." + b"0" * 15 + b"".join(len(x).to_bytes(4, "big") + x for x in body)


def test_a_volume_that_ends_inside_a_record_is_refused_and_a_live_chunk_is_not(tmp_path):
    raw = volume()
    assert len(L2.message_buffers(raw, whole=True)) == 4
    with pytest.raises(EOFError, match="middle of a record"):
        L2.message_buffers(raw[: len(raw) // 2], whole=True)
    assert len(L2.message_buffers(raw[: len(raw) // 2])) >= 2
    f = tmp_path / "KTBW20250805_231000_V06"
    for data in (b"", raw[: len(raw) // 2]):
        f.write_bytes(data)
        assert b._process_one_volume_worker(("KTBW", str(f), 27.0, 29.0, -83.0, -81.0, 3.0, 500.0, 0.0, 1.0))["not_read"]


@pytest.fixture
def gather(tmp_path, monkeypatch):
    """A gather of three volumes without a network; ``serve`` says what the archive gives for each."""
    names = [f"KTBW20250805_23{m:02d}00_V06" for m in (0, 5, 10)]
    serve = {n: b"good" * 64 for n in names}
    asked = []

    def download(sess, url, dest, timeout=45.0):
        if dest.exists() and dest.stat().st_size > 128:
            return dest
        asked.append(dest.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(serve[dest.name])
        return dest

    class Pool:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def map(self, f, xs): return [f(x) for x in xs]
        def submit(self, f, x):
            r = f(x)
            return type("R", (), {"result": lambda self: r})()

    seen = []
    monkeypatch.setattr(b, "s3_list_all", lambda s, bucket, prefix: [prefix + n for n in names] if "2025/08/05" in prefix else [])
    monkeypatch.setattr(b, "download_url", download)
    monkeypatch.setattr(b.cf, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(b, "_process_one_volume_worker", lambda j: {"icao": "KTBW"} if open(j[1], "rb").read(4) == b"good" else {"not_read": "EOFError: cut"})
    monkeypatch.setattr(b, "assemble_window_from_volume_results", lambda v, **k: seen.append(len(v)) or {"multi_doppler": {"n_radars_active": 1, "radars": ["KTBW"]}})
    monkeypatch.setattr(b, "screened_window", lambda r, e: (r, None))
    monkeypatch.setattr(b, "write_radar_obs_bundle", lambda r, d: {"counts": {}})
    monkeypatch.setattr(b, "fetch_and_build_surface_obs", lambda *a, **k: {})
    monkeypatch.setattr(b, "covering_sites", lambda *a, **k: ["KTBW"], raising=False)
    raw = tmp_path / "raw" / "nexrad_l2"

    def run():
        return b.build_archive_cycle_obs(t0_dt=dt.datetime(2025, 8, 5, 23, 15, tzinfo=dt.timezone.utc), bounds_wesn=(-83.2, -81.8, 27.2, 28.4),
                                         out_dir=tmp_path, window_min=15, cadence_min=15, max_radars=1, use_hrrr_bg=False)
    return raw, names, serve, asked, seen, run


def test_a_damaged_file_of_an_earlier_run_is_fetched_again(gather, capsys):
    raw, names, serve, asked, seen, run = gather
    first = run()
    site = next(raw.iterdir())
    (site / names[0]).write_bytes(b"cut!" * 64)
    (site / names[1]).write_bytes(b"")
    asked.clear()
    again = run()
    assert sorted(set(asked)) == names[:2] and again["volumes_left_out"] == []
    assert again["n_volumes_processed"] == first["n_volumes_processed"] == 3 and "left out" not in capsys.readouterr().err


def test_a_file_damaged_at_its_source_is_named_and_left_out(gather, capsys):
    raw, names, serve, asked, seen, run = gather
    serve[names[1]] = b"cut!" * 64
    rec = run()
    assert (rec["n_volumes_downloaded"], rec["n_volumes_processed"], seen[-1]) == (3, 2, 2)
    assert rec["volumes_left_out"] == [{"file": names[1], "reason": "EOFError: cut"}]
    assert f"radar file {names[1]} left out" in capsys.readouterr().err
    assert json.loads((raw.parents[1] / "obs_build_receipt.json").read_text())["volumes_left_out"] == rec["volumes_left_out"]
    serve.update({n: b"cut!" * 64 for n in names})
    for f in raw.rglob("*_V06"):
        f.unlink()
    with pytest.raises(FileNotFoundError, match="none of the 3 radar files could be read"):
        run()


def test_a_cut_wind_file_is_made_again_and_not_used(tmp_path, monkeypatch, capsys):
    t = dt.datetime(2025, 8, 5, 23, 0, tzinfo=dt.timezone.utc)
    f = tmp_path / "hrrr_20250805_23Z_wind_bg_3d_true_north.npz"
    f.write_bytes(b"PK\x03\x04 cut")

    class NoNet:
        def __getattr__(self, name):
            raise OSError("no network in this test")

    assert b.try_build_hrrr_wind_bg(NoNet(), tmp_path, t, 27.0, 29.0, -83.0, -81.0) is None
    assert not f.exists() and "it is made again" in capsys.readouterr().err
