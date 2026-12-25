"""An HRRR start: the memory check prices its preparation on the card before the download.

The breakage: the check priced the preparation of ERA5 and GFS starts
only.  An HRRR start was reported "ingest NOT PRICED" and said to fit on
the forecast's figure alone, while the native HRRR door admits its CUDA
preparation on its own price (tools/hrrr_single_domain_benchmark.py
``native_preparation_price``), made before any decode from the
``hrrr-native`` route row.  The check now takes that same price.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from woof.config import RunConfig
from woof.core import preflight as pf
from woof.experiment import experiment_from_run_config
from woof.ingest.preparation_price import (DOOR_PRICED_CHAINS, MEASURED_ROUTE_PEAKS,
                                            NOMINAL_SOURCE_INVENTORIES,
                                            price_preparation)

HRRR_ROW = next(row for row in MEASURED_ROUTE_PEAKS if row["route"] == "hrrr-native")


@pytest.fixture(autouse=True)
def _pricing_opens_no_device(monkeypatch):
    """The CUDA road is priced here, and pricing opens no device; the
    no-local-GPU ban would refuse the CUDA selection before any probe."""
    monkeypatch.setattr("woof.local_gpu.no_local_gpu", lambda: False)


def _hrrr_experiment(nx, ny, nz, hours):
    """A 3 km domain of the measured native HRRR run's shape."""
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=3000.0, dy=3000.0, ztop=20000.0,
                    dt=15.0, run_seconds=hours * 3600.0, terrain_opt=1,
                    moist=True, mp_physics=8, km_opt=4, bl_pbl_physics=1,
                    nwp_diagnostics=1, specified=True, spec_bdy_width=5,
                    sf_sfclay_physics=91, sf_surface_physics=2)
    return experiment_from_run_config(cfg, datetime(2024, 5, 21, 16))


def test_an_hrrr_start_is_priced_on_its_doors_own_preparation_price():
    nx, ny, nz = HRRR_ROW["domains"][0]
    exp = _hrrr_experiment(nx, ny, nz, hours=2)          # f00 to f02, as measured
    phases = pf.estimate_phases(exp, source="hrrr", forcing_interval_seconds=3600.0,
                                ingest_forcing_interval_seconds=3600.0,
                                preprocess_backend="cuda")
    assert phases.ingest_priced
    door = price_preparation("hrrr-native", [exp.root.run],
                             NOMINAL_SOURCE_INVENTORIES["hrrr-native"],
                             boundary_workers=2)
    assert phases.ingest_envelope_bytes == door.need_bytes
    # At or above the card peak that route was measured at (1e9-byte GB).
    assert phases.ingest_envelope_bytes >= HRRR_ROW["card_gb"] * 1e9
    assert "NOT PRICED" not in phases.verdict(phases.peak_envelope_bytes)


def test_a_longer_hrrr_start_keeps_the_doors_two_boundary_workers():
    exp = _hrrr_experiment(480, 400, 50, hours=8)
    phases = pf.estimate_phases(exp, source="hrrr", forcing_interval_seconds=3600.0,
                                ingest_forcing_interval_seconds=3600.0,
                                preprocess_backend="cuda")
    door = price_preparation("hrrr-native", [exp.root.run],
                             NOMINAL_SOURCE_INVENTORIES["hrrr-native"],
                             boundary_workers=DOOR_PRICED_CHAINS["prepared:hrrr"].boundary_workers)
    assert phases.ingest_envelope_bytes == door.need_bytes


#: A native HRRR preparation measured on the four-card machine on 21 Dec
#: 2026: 480 x 400 x 49 at 3 km over Iowa, f00 to f03, `woof go
#: --prepare-only`.  ``card_bytes`` is the card memory of its process tree
#: (nvidia-smi compute-apps every 0.2 s), ``door_need_bytes`` the price its
#: door admitted it on (the receipt's device_fit.need_bytes).
MEASURED_IOWA = {"nx": 480, "ny": 400, "nz": 49, "hours": 3,
                 "card_bytes": 5_215_617_024, "door_need_bytes": 6_264_923_670}


def test_the_check_prices_a_measured_hrrr_preparation_at_or_above_its_card_peak():
    row = MEASURED_IOWA
    exp = _hrrr_experiment(row["nx"], row["ny"], row["nz"], hours=row["hours"])
    phases = pf.estimate_phases(exp, source="hrrr", forcing_interval_seconds=3600.0,
                                ingest_forcing_interval_seconds=3600.0,
                                preprocess_backend="cuda")
    assert phases.ingest_envelope_bytes >= row["card_bytes"]
    assert phases.ingest_envelope_bytes <= 1.5 * row["card_bytes"]


def test_a_source_on_no_priced_road_still_says_so():
    exp = _hrrr_experiment(480, 400, 50, hours=3)
    phases = pf.estimate_phases(exp, source="rap", preprocess_backend="cuda")
    assert not phases.ingest_priced
