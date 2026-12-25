"""Postage stamps name each member in words a reader knows, built from the member's record (no CUDA).

Breakage this prevents (36-member wofs ladder, GFS 2026-12-08 00Z, 3 km, 300 x 300 km, 1 h): every postage stamp was
titled with the member record's canonical JSON identity ('{"cycle":"2026-12-08T00","donor"...' and
'{"branch":{"kind":"initialized-che...') under the subtitle "physics". The records here are the engine's own: the
wofs ladder's provenance (wofs_recipe.plan_ladder), the time-lagged and roster records (lineage.trajectory_records),
merged with member_id as the ensemble's production does, then written by write_product_frame and read back.
"""
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import numpy as np

from woof.ensemble import batch_products
from woof.ensemble.lineage import trajectory_records
from woof.ensemble.wofs_recipe import WofsOptions, plan_ladder

CYCLE = datetime(2026, 12, 8, 0, tzinfo=timezone.utc)
INTERNAL = ("{", "[", "donor", "branch", "initialized", "physics", "perturbation", "rung", "schema", "label")


def production_metadata(provenance):
    # production.py: {**previous, **request.provenance[member], "member_id": member} for member in member_order
    return tuple({**row, "member_id": member} for member, row in enumerate(provenance))


def stamp_attributes(tmp_path, metadata):
    """The postage source variable's member_labels / member_families as the product frame writes them."""
    from woof.netcdf_bridge import open_dataset
    count = len(metadata)
    lat = np.array([[35.0, 35.0], [35.1, 35.1]], dtype=np.float32)
    lon = np.array([[-98.0, -97.9], [-98.0, -97.9]], dtype=np.float32)
    members = np.zeros((count, 2, 2), dtype=np.float32)
    request = batch_products.FieldProducts("t2", "K", (273.15,), postage_stamp=True)
    outputs = {"t2:mean": np.zeros((2, 2), np.float32), "t2:spread": np.zeros((2, 2), np.float32),
               "t2:min": np.zeros((2, 2), np.float32), "t2:max": np.zeros((2, 2), np.float32),
               "t2:finite_count": np.full((2, 2), count, np.uint32),
               "t2:probability": np.zeros((1, 2, 2), np.float32), "t2:members": members}
    products = SimpleNamespace(calls=1, _xp=np, members=count, fields={"t2": members}, requests=(request,),
                               outputs=outputs, member_metadata=metadata)
    path = batch_products.write_product_frame(tmp_path / "frame.nc", products, valid_time="2026-12-08T01:00:00",
                                              latitude=lat, longitude=lon)
    with open_dataset(path) as dataset:
        variable = dataset.variables["t2_members"]
        labels = json.loads(variable.member_labels) if hasattr(variable, "member_labels") else None
        families = json.loads(variable.member_families) if hasattr(variable, "member_families") else None
    return labels, families


def readable(texts):
    return all(not any(word in text for word in INTERNAL) for text in texts)


def test_wofs_ladder_stamps_name_members_not_their_records(tmp_path):
    ladder = plan_ladder(source="gfs", cycle=CYCLE, start=CYCLE, end=CYCLE + timedelta(hours=1),
                         options=WofsOptions(members=36))
    table = ladder.ensemble_table()
    metadata = production_metadata(table["provenance"])
    assert metadata[0]["label"].startswith('{"cycle":"2026-12-08T00","donor"')   # the record shape of the run
    assert metadata[-1]["label"].startswith('{"branch":{"kind":"initialized-checkpoint"')
    labels, families = stamp_attributes(tmp_path, metadata)
    assert labels == [f"Member {n}" for n in range(1, 37)]
    assert readable(families) and "physics" not in families
    # One source: the line names the start cycle, which is what tells these members apart, short enough to share the
    # 480 px stamp's row with the valid time.  The ladder lags two GFS cycles back (DEFAULT_MAX_LAG_HOURS = 12 since
    # 325a465af0; it was 24).
    by_cycle = {row["cycle"]: family for row, family in zip(metadata, families)}
    assert by_cycle == {"2026-12-08T00": "Init 8 Dec 00Z", "2026-12-07T18": "Init 7 Dec 18Z", "2026-12-07T12": "Init 7 Dec 12Z"}


def test_time_lagged_records_name_the_cycle_and_never_the_parent_kind(tmp_path):
    cycles = [CYCLE - timedelta(hours=6 * k) for k in range(3)]
    records, _ = trajectory_records([{"source": "gfs", "cycle": c.isoformat()} for c in cycles])
    labels, families = stamp_attributes(tmp_path, production_metadata(records))
    assert labels == ["Member 1", "Member 2", "Member 3"]
    assert families == ["Init 8 Dec 00Z", "Init 7 Dec 18Z", "Init 7 Dec 12Z"]
    # One source at one cycle: nothing to tell the members apart by, so no family line ("physics" before).
    records, _ = trajectory_records([{"source": "gfs", "cycle": CYCLE.isoformat()}] * 2)
    assert stamp_attributes(tmp_path, production_metadata(records)) == (["Member 1", "Member 2"], None)
    # Two sources and two cycles: the source and the hour.
    records, _ = trajectory_records([{"source": "gfs", "cycle": CYCLE.isoformat()},
                                     {"source": "hrrr", "cycle": (CYCLE - timedelta(hours=1)).isoformat()}])
    assert stamp_attributes(tmp_path, production_metadata(records))[1] == ["GFS 00Z", "HRRR 23Z"]


def test_a_roster_of_kept_ladder_members_keeps_the_order_numbers(tmp_path):
    # Members 1 and 4 of a ladder, run as a roster of their own (numbered 0 and 1): the variants keep the order's names.
    cycles = [CYCLE, CYCLE - timedelta(hours=18)]
    records, _ = trajectory_records([{"source": "gfs", "cycle": c.isoformat()} for c in cycles],
                                    variants=[{"name": "m0000-base"}, {"name": "m0003-base"}])
    labels, families = stamp_attributes(tmp_path, production_metadata(records))
    assert labels == ["Member 1", "Member 4"]
    assert families == ["Init 8 Dec 00Z", "Init 7 Dec 06Z"]
    # Arms that name no member, or one member twice, keep the roster's places.
    records, _ = trajectory_records([{"source": "gfs", "cycle": CYCLE.isoformat()}] * 2,
                                    variants=[{"name": "m0003-base"}, {"name": "m0003-thompson-ysu"}])
    assert stamp_attributes(tmp_path, production_metadata(records))[0] == ["Member 1", "Member 2"]


def test_a_json_string_is_never_a_label_and_internal_families_are_dropped():
    products = SimpleNamespace(members=3, member_labels=['{"cycle":"2026-12-08T00"}', '["m01"]', "m05"],
                               member_families=["physics", "ai", "rrfs"])
    assert batch_products._member_stamp_metadata(products) == (["", "", "m05"], ["", "", "RRFS"])
    rows = ({"member_id": 0, "label": '{"branch":{"kind":"initialized-checkpoint"}}', "parent_family": "physics"},
            {"member_id": 1, "key": "m05", "provenance": {"parent_family": "HRRR"}})
    assert batch_products._member_stamp_metadata(SimpleNamespace(members=2, member_metadata=rows)) == (
        ["Member 1", "m05"], ["", "HRRR"])
