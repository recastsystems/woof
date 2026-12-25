"""An AI-model start for a box across Greenwich (the UK, France, Spain, Ghana).

Named breakage: `woof fetch --source earth2` and `woof earth2` refused every such box with "the
selected crop crosses 0 degrees; split it into two areas", after the user had chosen the domain."""
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof import earth2_run, earth2_runner as runner
from woof.earth2_fetch_cache import covers_area

UK = [49., -11., 60., 3.]
LON = np.arange(1440) * .25


def test_the_uk_box_is_one_crop_and_the_globe_stays_whole():
    assert earth2_run.crop_box(UK) == [48.5, 348.5, 60.5, 3.5]
    assert earth2_run.crop_box([30, -100, 40, -85]) == [29.5, 259.5, 40.5, 275.5]
    # -180..180 came out as the one-degree strip 179.5..180.5
    assert earth2_run.crop_box([-90, -180, 90, 180]) == [-90., 0., 90., 360.]
    assert covers_area([48., 340., 61., 5.], earth2_run.crop_box(UK))
    assert not covers_area([48., 350., 61., 5.], earth2_run.crop_box(UK))


def test_a_uk_fetch_reaches_the_runner(tmp_path, monkeypatch):
    seen = {}

    def stop(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop before inference")
    monkeypatch.setattr(earth2_run, "reuse_completed", stop)
    from datetime import datetime
    with pytest.raises(RuntimeError, match="stop before inference"):
        earth2_run.run_model(model="fcn3", cycle=datetime(2025, 1, 24), hours=6, area=UK, out=tmp_path)
    assert seen["crop"] == [48.5, 348.5, 60.5, 3.5]


def test_the_two_pieces_join_in_map_order():
    columns, longitudes = runner.greenwich_columns(LON, 348.5, 3.5)
    assert longitudes[0] == -11.5 and longitudes[-1] == 3.5
    assert np.all(np.diff(longitudes) == .25)
    assert np.array_equal(LON[columns] % 360, longitudes % 360)
    with pytest.raises(ValueError, match="no model column"):
        runner.greenwich_columns(LON[400:800], 348.5, 3.5)


def test_every_frame_holds_the_joined_box(tmp_path):
    submitted = []
    backend = runner.ParallelFrames.__new__(runner.ParallelFrames)
    backend.output, backend.members, backend.seeds, backend.member_outputs = tmp_path / "earth2.nc", [0, 1], [333, 334], None
    backend.attributes, backend.geolocation, backend.pending, backend.workers = {}, {}, [], 3
    backend.executor = SimpleNamespace(submit=lambda op, *args: submitted.append(args))
    backend.columns = runner.greenwich_columns(LON, 348.5, 3.5)
    lat = np.arange(60.5, 48.4, -.25)
    coords = OrderedDict(ensemble=np.array([0, 1]), lead_time=np.array([np.timedelta64(6, "h")]), lat=lat, lon=LON)
    field = np.broadcast_to(LON, (2, 1, lat.size, LON.size)).copy()
    backend.write([field], coords, ["t2m"])
    assert len(submitted) == 2 and coords["lon"].size == 1440  # the workflow's own axis is not touched
    for args in submitted:
        path, arrays, written = args[:3]
        assert arrays[0].shape == (1, lat.size, 61) and written["lon"].size == 61
        assert np.array_equal(arrays[0][0, 0] % 360, written["lon"] % 360)


def test_the_member_route_takes_the_same_box():
    source = Path(earth2_run.__file__).with_name("earth2_members.py").read_text(encoding="utf-8")
    assert "fit one longitude interval" not in source and "crop_box(area)" in source
