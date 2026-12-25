"""HRRR's soil water, lent to another start, keeps HRRR's wetness on our soil.

The donor analysis is RUC's own, but its volume of water belongs to HRRR's soil
class.  Copied onto the class the default geography names there, a Great Lakes
start (20 Dec 2026 12Z) held 90 mm of plant-available water in the top metre
where HRRR held 114.
"""

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pytest

from woof.ingest import land_state as ls

NODES = np.array([0.0, 0.01, 0.04, 0.10, 0.30, 0.60, 1.00, 1.60, 3.00])
PROJECTION = {"lat1": 21.138123, "lon1": 237.280472, "latin1": 38.5, "latin2": 38.5,
              "lov": 262.5, "dlon": 3000.0, "dlat": 3000.0, "nx": 1799, "ny": 1059}
SAND, SANDY_LOAM, WATER = 1, 3, 14


@dataclass(frozen=True)
class _State:
    soil_moisture: np.ndarray
    liquid_moisture: np.ndarray
    level_depths: np.ndarray
    landmask: np.ndarray


def _classes():
    with np.load(ls._TABLE.parent / "ruc-soil-class-hrrr-conus-v4.npz") as stored:
        return stored["soil_class"].astype(int)


def _lend(monkeypatch, soil_type, *, when=datetime(2026, 7, 20, 12, tzinfo=timezone.utc), water=0.09):
    """The donor step on target cells that sit on HRRR's own sand cells."""

    classes = _classes()
    j, i = np.nonzero(classes == SAND)
    keep = np.linspace(0, j.size - 1, soil_type.size).astype(int)
    j, i = j[keep], i[keep]
    grid = ls._donor_grid(PROJECTION, 6370000.0)
    lat, lon = grid.ij_to_latlon(i + 1.0, j + 1.0)
    shape = soil_type.shape
    context = type("C", (), {"latitude": np.asarray(lat).reshape(shape), "cache_dir": None,
                             "longitude": np.asarray(lon).reshape(shape), "valid_time": when})()
    values = np.full((9, 1059, 1799), 0.30, dtype=np.float32)
    values[:, classes == SAND] = water
    monkeypatch.setattr(ls, "_fetch_donor_file", lambda *a, **k: "donor.grib2")
    monkeypatch.setattr(ls, "_decode_donor", lambda *a, **k: (values, NODES, dict(PROJECTION)))
    monkeypatch.setattr(ls, "_donor_reason", lambda *a, **k: None)
    state = _State(np.full((9,) + shape, 0.25, np.float32), np.full((9,) + shape, 0.25, np.float32),
                   NODES, np.ones(shape))
    return ls.apply_land_state_donor(state, sf_surface_physics=3, context=context,
                                     receipt={"source_soil_model": "noah"},
                                     landmask=np.ones(shape), soil_type=soil_type)


def _index(theta, cls):
    from woof.core.noah import load_tables
    table = load_tables(mminsl="STAS-RUC")
    wilt, ref = float(table.wltsmc[cls - 1]), float(table.refsmc[cls - 1])
    return (theta - wilt) / (ref - wilt)


def test_another_soil_takes_the_wetness_not_the_volume(monkeypatch):
    state, receipt = _lend(monkeypatch, np.full((4, 5), SANDY_LOAM))
    # Cells inside a sand area: every donor cell round the point is sand.
    want = _index(0.09, SAND)
    assert want == pytest.approx(0.404, abs=0.002)
    assert np.allclose(_index(state.soil_moisture, SANDY_LOAM), want, atol=2e-2)
    assert float(state.soil_moisture.min()) > 0.15  # 0.09 lies below this soil's wilting point, 0.095
    assert np.array_equal(state.soil_moisture, state.liquid_moisture)
    assert receipt["donor"]["cells_of_another_soil"] == 20


def test_the_same_soil_keeps_the_volume_to_the_bit(monkeypatch):
    state, receipt = _lend(monkeypatch, np.full((4, 5), SAND))
    assert np.all(np.abs(state.soil_moisture - np.float32(0.09)) < 2e-6)
    assert receipt["donor"]["cells_of_another_soil"] == 0


def test_an_analysis_older_than_the_class_map_keeps_its_volume(monkeypatch):
    state, receipt = _lend(monkeypatch, np.full((4, 5), SANDY_LOAM),
                           when=datetime(2019, 7, 1, 12, tzinfo=timezone.utc))
    assert np.all(np.abs(state.soil_moisture - np.float32(0.09)) < 2e-6)
    assert receipt["donor"]["cells_of_another_soil"] == 0


def test_the_class_map_is_hrrrs_grid():
    classes = _classes()
    assert classes.shape == (1059, 1799) and classes.min() >= 1 and classes.max() <= 19
    assert (classes == WATER).mean() > 0.1


def test_strict_mode_copies_the_volume_from_the_same_cells(monkeypatch):
    import woof.wrf_exact as wrf_exact
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    state, receipt = _lend(monkeypatch, np.full((4, 5), SANDY_LOAM))
    assert float(np.median(state.soil_moisture)) == pytest.approx(0.09, abs=1e-5)
    assert receipt["donor"]["cells_of_another_soil"] == 0
