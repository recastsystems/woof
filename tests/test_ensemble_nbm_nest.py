"""The ensemble collector's NBM snow ratio on a nested run: each grid reads its own NBM step index and waits for it.

THE BREAKAGE (a recorded run, gpuwm 3.0.14, 14 Dec 2026: an HRRR 17Z wofs ensemble of 10 members, d01 3 km
172 x 142 inside it d02 1 km 456 x 366): d01 offered snow_nbm_total at 18Z to 23Z and d02 at none
of its 7 hours, 23 ensemble products fewer. NBM covers every d02 cell (rw_nbm_slr on d02's own grid: 166,896 of
166,896 cells, NBM 2026121417, 6 steps), but the folder held only d01's index: d02's first outputs came 21 to 32 s
after d01's, and nothing made the nest's index before its first interval was added up. The collector, which waited
once per folder and only for the step's mark, then read the folder's index (d01's), found another grid and dropped
the nest's NBM-ratio snowfall for the whole run. Here each grid waits once for its own index while the mark is there.
"""
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from woof.ensemble import precip_type as pt

START = 1_797_267_600          # 2026-12-14 17Z, the run's start and the NBM cycle
STEPS = 6


def _grid(ny, nx, lat0, lon0, step):
    lat = (lat0 + step * np.arange(ny, dtype=np.float32))[:, None] * np.ones((1, nx), np.float32)
    lon = np.ones((ny, 1), np.float32) * (lon0 + step * np.arange(nx, dtype=np.float32))[None, :]
    return lat.astype(np.float32), lon.astype(np.float32)


#: The two grids' shapes as on the run (d02 inside d01); the coordinates are a plain lattice over the same place.
D01 = _grid(142, 172, 26.06, -84.35, 0.03)
D02 = _grid(366, 456, 26.36, -84.03, 0.01)


def _write_step(folder: Path, grid, ratio: float, *, folder_index: bool):
    """What rw_nbm_slr writes for one grid: a plane per NBM step, the grid's own index, and the folder's."""
    lat, lon = grid
    key = pt.nbm_grid_key(lat, lon)
    steps = []
    for lead in range(1, STEPS + 1):
        name = f"snowlr_2026121417_co_f{lead:03d}_{key}.f32"
        np.full(lat.shape, ratio + lead, "<f4").tofile(folder / name)
        steps.append({"lead": lead, "period_start_unix": START + (lead - 1) * 3600,
                      "period_end_unix": START + lead * 3600, "file": name})
    index = {"schema": "rw-wrfbatch.nbm-slr-index.v1", "ny": lat.shape[0], "nx": lat.shape[1], "steps": steps,
             "choice": {"cycle": "2026121417", "domain": "co", "grid": key}}
    for target in [f"snowlr_index-{key}.json"] + ([pt.NBM_INDEX] if folder_index else []):
        part = folder / (target + ".part")
        part.write_text(json.dumps(index))
        part.replace(folder / target)


def _valid(hour):
    return f"2026-12-14_{hour:02d}:00:00"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "_NBM_WAITED", set())
    # A wait here ends on the index or the mark, well inside a minute even on a loaded host; only
    # test_each_grid_waits_once reaches the limit, and it sets a short one of its own.
    monkeypatch.setattr(pt, "NBM_WAIT_SECONDS", 60.0)
    monkeypatch.delenv(pt.NBM_RATIO_ENV, raising=False)
    return tmp_path


def test_the_nest_reads_its_own_index_at_every_hour_its_parent_does(folder):
    # The box's step for the nest, then the parent last, as the worker runs them: each hour after the start has a
    # plane on both grids, and the start frame (17Z) on neither (it needs no ratio).
    _write_step(folder, D02, 10.0, folder_index=True)
    _write_step(folder, D01, 20.0, folder_index=True)
    for name, (lat, lon), base in (("d01", D01, 20.0), ("d02", D02, 10.0)):
        found = {h: pt.nbm_ratio_plane(lat, lon, _valid(h), folder) for h in range(17, 24)}
        assert found[17] is None, name
        for h in range(18, 24):
            assert found[h] is not None and found[h].shape == lat.shape, (name, h)
            assert float(found[h][0, 0]) == base + (h - 17), (name, h)


def test_the_parents_index_is_never_read_for_the_nest(folder):
    # The run's own state: the folder held d01's index only. The nest gets no plane at any hour, never d01's.
    _write_step(folder, D01, 20.0, folder_index=True)
    assert all(pt.nbm_ratio_plane(*D02, _valid(h), folder) is None for h in range(17, 24))
    assert pt.nbm_ratio_plane(*D01, _valid(18), folder) is not None


def _parent_written_step_running(folder):
    _write_step(folder, D01, 20.0, folder_index=True)
    (folder / pt.NBM_PENDING).write_text(f"{START}\n")


def test_the_parent_does_not_wait_on_the_nests_step(folder):
    # The parent's index is written while the step is still marked running (the nest's first frame lands later, so
    # its index comes later): the parent's frame reads its own plane at once.
    _parent_written_step_running(folder)
    began = time.monotonic()
    parent = pt.nbm_ratio_plane(*D01, _valid(18), folder)
    seconds = time.monotonic() - began
    assert parent is not None and float(parent[0, 0]) == 21.0
    assert seconds < pt.NBM_WAIT_SECONDS / 2, (
        f"the parent, its own index written, waited {seconds:.1f} s on the nest's step")


def test_a_nest_asked_after_its_parent_waits_for_its_own_index(folder):
    _parent_written_step_running(folder)
    assert pt.nbm_ratio_plane(*D01, _valid(18), folder) is not None

    def nest_step():
        time.sleep(0.5)
        _write_step(folder, D02, 10.0, folder_index=False)
        time.sleep(0.3)
        (folder / pt.NBM_PENDING).unlink()

    writer = threading.Thread(target=nest_step)
    writer.start()
    try:
        nest = pt.nbm_ratio_plane(*D02, _valid(18), folder)
    finally:
        writer.join()
    assert nest is not None, "the nest read its parent's index instead of waiting for its own"
    assert nest.shape == D02[0].shape and float(nest[0, 0]) == 11.0


def test_each_grid_waits_once(folder, monkeypatch):
    # A grid whose step never writes its index waits once (the mark gone or the limit reached), not at every frame.
    monkeypatch.setattr(pt, "NBM_WAIT_SECONDS", 3.0)
    (folder / pt.NBM_PENDING).write_text(f"{START}\n")
    began = time.monotonic()
    assert pt.nbm_ratio_plane(*D02, _valid(18), folder) is None
    first = time.monotonic() - began
    began = time.monotonic()
    assert pt.nbm_ratio_plane(*D02, _valid(19), folder) is None
    again = time.monotonic() - began
    # A second wait would take the whole limit again; half of it is room for a loaded host.
    assert first >= pt.NBM_WAIT_SECONDS * 0.9 and again < pt.NBM_WAIT_SECONDS / 2
