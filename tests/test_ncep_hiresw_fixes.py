"""The four engine fixes the NCEP HiresW ARW rows needed (wave 2, 6 Nov 2026), each with the breakage it prevents.

- An auxiliary history stream (HiresW sets auxhist3_interval = 60) is not a history frame: on the HI row the
  GRIB2 exporter refused every auxhist file ("missing U") and the run counted 49 frames as 98.
- A run on RRTM longwave and Dudhia shortwave reserves no RRTMGP working set: the HI row was priced at
  8.95 GiB resident on a 16 GiB card and sent to the host tile store.
- [fetch].initial_source on a source whose chain never reads it is refused: the CONUS row asked for the RAP
  analysis and started from the GFS lead without a word.
- A domain outside CONUS is graded on its own MRMS mosaic: the Hawaii radar hours stayed pending against the
  CONUS mosaic, and the Alaska box (across 180) was sent to CONUS.
"""
from __future__ import annotations

from dataclasses import replace

import pytest


def test_auxhist_stream_is_not_a_history_frame():
    from woof.progress_log import is_history_frame

    assert is_history_frame("/run/wrfout_d01_2026-12-01_12:00:00")
    assert not is_history_frame("/run/auxhist3_d01_2026-12-01_12:00:00")
    assert not is_history_frame("/run/wrfrst_d01_2026-12-01_18:00:00")


def test_frame_consumers_hear_history_frames_only():
    from woof.prepared_single_domain_forecast import _history_frames_only

    heard = []
    sink = _history_frames_only(lambda **event: heard.append(event["path"]))
    sink(path="/run/wrfout_d01_2026-12-01_13:00:00")
    sink(path="/run/auxhist3_d01_2026-12-01_13:00:00")
    assert heard == ["/run/wrfout_d01_2026-12-01_13:00:00"]
    assert _history_frames_only(None) is None


def test_rrtm_dudhia_reserves_no_rrtmgp_transient():
    from tilestream.autoplan import FOOTPRINTS, RADIATION_TRANSIENT_BYTES

    rungs = [r for r in FOOTPRINTS if RADIATION_TRANSIENT_BYTES.get(r)]
    assert rungs, "no rung carries a measured RRTMGP transient"
    fp = replace(FOOTPRINTS[rungs[0]], prepared_memory=None)
    assert replace(fp, rrtmgp=True).radiation_transient_bytes == RADIATION_TRANSIENT_BYTES[rungs[0]]
    assert replace(fp, rrtmgp=False).radiation_transient_bytes == 0


def test_initial_source_on_a_chain_that_never_reads_it_is_refused():
    from woof.go_cli import GoRefusal, checked_config_fetch_cycle
    from woof.source_drivability import candidate_route_chain

    assert candidate_route_chain("gfs") != "prepared:staged"
    with pytest.raises(GoRefusal, match="initial_source"):
        checked_config_fetch_cycle({"source": "gfs", "initial_source": "rap",
                                    "cycle": "2026-12-01T06", "hours": 6})


def test_initial_source_on_the_staged_chain_is_not_refused_for_it():
    from woof.go_cli import GoRefusal, checked_config_fetch_cycle
    from woof.source_drivability import candidate_route_chain

    if candidate_route_chain("gfs-pressure") != "prepared:staged":
        pytest.skip("gfs-pressure is not on the staged chain in this build")
    try:
        checked_config_fetch_cycle({"source": "gfs-pressure", "initial_source": "rap",
                                    "cycle": "2026-12-01T06", "hours": 6})
    except GoRefusal as exc:
        assert "initial_source" not in str(exc), exc


@pytest.mark.parametrize("bbox, region", [
    ((-162.5, 16.0, -151.0, 24.5), "HAWAII"),      # HiresW HI
    ((-69.5, 15.5, -62.5, 20.5), "CARIB"),         # HiresW PR
    ((170.0, 48.0, -120.0, 73.0), "ALASKA"),       # HiresW AK, across 180
    ((-125.0, 22.0, -66.0, 50.0), "CONUS"),
    (None, "CONUS"),
])
def test_mrms_mosaic_follows_the_domain(bbox, region):
    from woof.verification_visuals import mrms_region

    assert mrms_region(bbox) == region
