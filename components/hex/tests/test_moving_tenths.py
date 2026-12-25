"""P10, P50 and P90 of the storm-following ensemble's wind and pressure: the common rule (the value where the running weight reaches
the share; halfway to the next one where it meets the share exactly).  Fails with 55d0b4bb3 (P50 of 8 is the 4th, P90 of 10 the
highest, P50 of 12 the 7th); passes with tenths.patch."""
import json

import numpy as np
import pytest

from woof.hex.moving_members import moving_ensemble_products


def lead(tmp_path, n):
    weight = (1.0 / 1.0) / float(n)
    rows = []
    for i in range(n):
        folder = tmp_path / f"m{i}"; folder.mkdir()
        (folder / "controller.json").write_text(json.dumps(dict(frames=[dict(model_seconds=0.0, fix=dict(
            ok=True, lat=25.0, lon=-80.0, mslp_min_hpa=float(i + 1), vmax10_ms=float(i + 1)))])))
        rows.append(dict(id=f"m{i}", weight=weight, out=str(folder)))
    return moving_ensemble_products(rows, tmp_path)["leads"][0]["vmax10_ms"]


@pytest.mark.parametrize("n", [2, 3, 4, 5, 8, 9, 10, 12, 16, 20, 24, 30, 31])
def test_the_shares_follow_one_rule_at_every_size(tmp_path, n):
    got = lead(tmp_path, n)
    want = np.quantile(np.arange(1, n + 1), [.1, .5, .9], method="averaged_inverted_cdf")
    assert [got["p10"], got["p50"], got["p90"]] == pytest.approx(list(want))


def test_the_track_spread_ends_where_one_member_is_left(tmp_path):
    """Fails without the repair: 0 km at the hours after the other member stopped, drawn as if the members agreed."""
    rows = []
    for i, hours in enumerate((3, 1)):
        folder = tmp_path / f"m{i}"; folder.mkdir()
        (folder / "controller.json").write_text(json.dumps(dict(frames=[dict(model_seconds=3600.0 * h, fix=dict(
            ok=True, lat=25.0 + 0.1 * i * h, lon=-80.0, mslp_min_hpa=990.0, vmax10_ms=30.0)) for h in range(hours + 1)])))
        rows.append(dict(id=f"m{i}", weight=0.5, out=str(folder)))
    leads = moving_ensemble_products(rows, tmp_path)["leads"]
    assert [("track_rms_km" in r, r["fixes"], "lat" in r) for r in leads] == [
        (True, 2, True), (True, 2, True), (False, 1, True), (False, 1, True)]
    assert leads[1]["track_rms_km"] > 1.0
