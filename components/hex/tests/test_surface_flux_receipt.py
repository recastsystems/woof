import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest


from woof.hex.torch_bridge.training import station_provenance as provenance


@pytest.fixture
def station_case(tmp_path):
    init = tmp_path / "init.nc"
    init.write_bytes(b"initial conditions")
    (tmp_path / "plan.json").write_bytes(b"recorded commands")
    record = {
        "init_sha256": hashlib.sha256(init.read_bytes()).hexdigest(),
        "limited_area_case": {"start_time": "2024-04-26_15:00:00"},
    }
    rows = np.array([[7, 280.5, 275.0], [3, 288.0, np.nan]])
    return tmp_path, init, record, rows


def test_scoring_matches_new_and_legacy_receipts(station_case):
    path, init, rec, rows = station_case
    context = provenance.station_context(path, rec, init, rows, None)
    receipt = dict(context, loss=0.21, gradient=[0.1, -0.3], weights=[0.0, 0.0])
    np.testing.assert_array_equal(provenance.validate_station_reverse(receipt, context, 0.21), receipt["gradient"])
    del receipt["station_rows_sha256"], receipt["station_mask_sha256"]
    assert provenance.validate_station_reverse(receipt, context, 0.21 + 1e-15).shape == (2,)
    with pytest.raises(ValueError, match="baseline station loss"):
        provenance.validate_station_reverse(receipt, context, 0.22)
    with pytest.raises(ValueError, match="td_count"):
        provenance.validate_station_reverse(dict(receipt, td_count=4), context, 0.21)


@pytest.mark.parametrize(("override", "error"), [
    ({"weights": [0.0, 0.01]}, "zero weights"),
    ({"weights": []}, "zero weights"),
    ({"plan_sha256": "other tape"}, "plan_sha256"),
    ({"cycle": "2024-04-25T15"}, "cycle"),
    ({"init_sha256": "another mesh"}, "init_sha256"),
    ({"station_mask_sha256": "changed mask"}, "station-cell masks"),
    ({"t_count": 12}, "t_count"),
    ({"gradient": [3]}, "two finite"),
    ({"gradient": [1, float("nan")]}, "two finite"),
])
def test_reject_mismatched_reverse(station_case, override, error):
    path, init, rec, rows = station_case
    ctx = provenance.station_context(path, rec, init, rows, "mask")
    native = dict(ctx, weights=[0, 0], loss=1.5, gradient=[0.1, -0.3])
    with pytest.raises(ValueError, match=error):
        provenance.validate_station_reverse(native | override, ctx, 1.5)


def test_row_fingerprint_checks_data_and_keeps_platform_independence(station_case):
    path, init, rec, rows = station_case
    ctx = provenance.station_context(path, rec, init, rows, None)
    assert ctx == provenance.station_context(path, rec, init, np.asfortranarray(rows.astype(">f8")), None)
    changed = rows.copy()
    changed[1, 1] += 0.25
    other = provenance.station_context(path, rec, init, changed, None)
    with pytest.raises(ValueError, match="matched station rows"):
        provenance.validate_station_reverse(dict(ctx, weights=[0, 0], loss=1.5, gradient=[1, 2]), other, 1.5)
    init.write_bytes(b"other forecast")
    with pytest.raises(ValueError, match="initial conditions"):
        provenance.station_context(path, rec, init, rows, None)
