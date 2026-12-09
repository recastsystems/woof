"""The several-rank gfs-sfcf frame does not hold rank 0 (gpuwm-hex 0.7.6 on 8 cards, 9 Dec 2026).

THE BREAKAGE: the several-rank history build wrote each gfs-sfcf file with GfsWriter.write_now, so rank 0 waited
about 1.9 s at the hour-2 frame of a 60 km gfs_v17 run on 8 cards (0.07 s on 0.7.3). The job now owns its arrays and
is queued with submit."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from woof.hex import gfs_history


def test_a_detached_job_owns_its_arrays():
    source = {"t2": np.arange(6, dtype=np.float64), "psfc": np.ones(6, dtype=np.float32)}
    rows = {"tmp2m": np.zeros(6, dtype=np.float32)}
    job = {"path": "gfs-sfcf.x.nc", "step": 10, "arrays": source, "rows": rows}
    detached = gfs_history.detached_job(job)
    source["t2"][:] = -1.0
    rows["tmp2m"][:] = 7.0
    assert np.array_equal(detached["arrays"]["t2"], np.arange(6, dtype=np.float64))
    assert np.all(detached["rows"]["tmp2m"] == 0.0)
    assert detached["arrays"]["t2"].dtype == np.float64 and detached["rows"]["tmp2m"].dtype == np.float32
    assert detached["path"] == job["path"] and detached["step"] == 10


def test_the_several_rank_build_queues_the_detached_job():
    text = (Path(gfs_history.__file__).parent / "drivers" / "samehost_forecast_v841.py").read_text()
    assert "gfs_ranks_writer.write_now(" not in text
    assert "gfs_ranks_writer.submit(gfs_history_module.detached_job(job))" in text
