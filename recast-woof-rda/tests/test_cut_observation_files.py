"""An observation file that broke off costs its own reports, not the analysis."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from woof_rda.engines.fourdvar.whole_files import whole


@pytest.fixture
def folder(tmp_path):
    rng = np.random.default_rng(1)
    for name in ("vad_a.npz", "vad_b.npz", "vad_c.npz", "vad_d.npz"):
        np.savez_compressed(tmp_path / name, u=rng.normal(size=4000), v=rng.normal(size=4000))
    data = (tmp_path / "vad_b.npz").read_bytes()
    (tmp_path / "vad_b.npz").write_bytes(data[: len(data) // 2])
    (tmp_path / "vad_c.npz").write_bytes(b"")
    bad = bytearray((tmp_path / "vad_d.npz").read_bytes())
    bad[len(bad) // 3] ^= 0xFF
    (tmp_path / "vad_d.npz").write_bytes(bytes(bad))
    return tmp_path


def test_cut_empty_and_damaged_files_are_named_once_and_left_out(folder, capsys):
    files = sorted(folder.glob("*.npz"))
    assert whole(files) == whole(files) == [folder / "vad_a.npz"]
    err = capsys.readouterr().err
    assert all(err.count(f"vad_{x}.npz cannot be read") == 1 for x in "bcd") and "vad_a" not in err


def test_the_reader_of_a_kind_goes_on_with_the_whole_files(folder):
    runner = pytest.importorskip("woof_rda.engines.fourdvar.runner")
    assert runner._find_all(folder, ("vad_*.npz",)) == [folder / "vad_a.npz"]
    (folder / "station_offsets_x.csv").write_text("")
    assert runner._find_all(folder, ("station_offsets_*.csv",)) == [folder / "station_offsets_x.csv"]


def test_a_cut_station_file_leaves_the_radar(tmp_path, capsys):
    runner = pytest.importorskip("woof_rda.engines.fourdvar.runner")
    from woof_rda.obs import build_cycle_obs as b

    t0 = dt.datetime(2026, 12, 21, 8, tzinfo=dt.timezone.utc)
    (tmp_path / b.surface_obs_filename(t0, holdout=False, minute_stamped=True)).write_bytes(b"\x89HDF\r\n\x1a\n" + b"0" * 40)
    assert runner._buildobs_surface_points([tmp_path], t0) == (None, None)
    assert "goes on without its stations" in capsys.readouterr().err


def test_a_cut_station_file_leaves_the_radar_in_the_fast_engine_too(tmp_path, capsys):
    fd = pytest.importorskip("woof_rda.engines.fast.cycle_driver")
    from woof_rda.obs import build_cycle_obs as b

    t0 = dt.datetime(2026, 12, 21, 8, tzinfo=dt.timezone.utc)
    (tmp_path / b.surface_obs_filename(t0, holdout=False, minute_stamped=True)).write_bytes(b"\x89HDF\r\n\x1a\n" + b"0" * 40)
    assert fd.stations_or_none(tmp_path, t0, t0 - dt.timedelta(minutes=15)) is None
    assert "goes on without its stations" in capsys.readouterr().err
