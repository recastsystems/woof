"""A moving two-way nest and its parent's precipitation totals (3.0.16).

At the first feedback after a move, WRF's "avg" rule replaces the parent's own totals on the cells newly inside the
child's feedback window with the nest's. The ensemble door refused that as a reset and stopped at the first move
(move.toml, box run 20261212T184028Z: "member cumulative precipitation reset ... member/grid=(1, 0, 0), ticks
900->1200 s, 7 cells, -5.6e-5 mm"), and every map differenced the replacement as rain lost.
"""
from __future__ import annotations

import json
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_netcdf_writer_bridge

from woof.ensemble import batch_product_output
from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector
from woof.ensemble.batch_products import FieldProducts

S = 1_000_000
D01 = (1, 0, 0, "d01-fixed-grid")


def _collector(path, **options):
    return HeadlineDiagnosticCollector(path, members=1, renderer="rw_wrfbatch", start_time=datetime(2026, 12, 12, 6),
        requests=(FieldProducts("rain_total", "mm", (1,)),), array_module=np, **options)


def _move(cells, replaced, serial="d02-g1-t1200000000"):
    j, i = (np.asarray(values, np.int32) for values in zip(*cells))
    return {"serial": serial, "child_grid_id": 2, "parent_grid_id": 1, "elapsed_us": 1200 * S,
            "placement_generation": 1, "i_parent_start": 4, "j_parent_start": 2,
            "feedback_window": [4, 6, 2, 4], "previous_feedback_window": [3, 5, 1, 3],
            "fields": ["RAINNC", "RAINC", "RAINSH"], "j": j, "i": i,
            "replaced_mm": np.asarray(replaced, np.float32)}


def _frames():
    """d01 totals at 0, 900 and 1200 s across move 1, the parent's own record and the move as the engine records it.

    (4, 6) had the box run's 5.5646e-05 mm and the nest none: it falls to exactly 0. (2, 6) had 0.4 mm of its own by
    the move and the nest 0.25 there. At (3, 6) the nest had more than the parent (0.02 against nothing).
    """
    zero = np.zeros((6, 8), np.float32)
    early = zero.copy()
    early[0, 0], early[2, 6], early[4, 6] = 1.0, 0.3, np.float32(5.5646e-05)
    own = early.copy()
    own[2, 6] = 0.4
    fed = own.copy()
    fed[2, 6], fed[3, 6], fed[4, 6] = 0.25, 0.02, 0.0
    move = _move([(2, 6), (3, 6), (4, 6)], [np.float32(0.4) - np.float32(0.25), -0.02, np.float32(5.5646e-05)])
    return zero, early, own, fed, move


def test_the_door_lets_a_parent_total_fall_only_where_a_move_replaced_it(tmp_path):
    zero, early, own, fed, move = _frames()
    base = _collector(tmp_path / "base")
    base._record_rain(D01, 0, zero)
    base._record_rain(D01, 900 * S, early)
    with pytest.raises(ValueError, match="cumulative precipitation reset"):
        base._record_rain(D01, 1200 * S, fed)          # what 3.0.15 does with no record of the move

    door = _collector(tmp_path / "door")
    door._record_rain(D01, 0, zero)
    door._record_rain(D01, 900 * S, early)
    history = door._record_rain(D01, 1200 * S, fed, relocations=[move])
    np.testing.assert_allclose(history[1200 * S], own, atol=1e-7)   # the parent's own record: the rain that fell
    np.testing.assert_array_equal(history["relocation_carry"][[2, 3, 4], [6, 6, 6]], move["replaced_mm"])
    row = door.receipt()["rain_relocations"][-1]
    assert row["kind"] == batch_product_output.TWO_WAY_MOVE and row["member_grid"] == [1, 0, 0] and row["ticks_us"] == 1200 * S
    assert (row["child_grid_id"], row["child_i_parent_start"], row["child_j_parent_start"]) == (2, 4, 2)
    assert row["cells"] == 3 and row["cells_decreased"] == 2
    assert row["largest_decrease_mm"] == pytest.approx(0.05, abs=1e-6)
    assert row["replaced_mm_min"] == pytest.approx(-0.02)
    # The same frame seen again (the counter capture, then the history) and later frames do not apply it twice.
    door._record_rain(D01, 1200 * S, fed, relocations=[move])
    later = fed + np.float32(0.01)
    history = door._record_rain(D01, 1500 * S, later, relocations=[move])
    np.testing.assert_allclose(history[1500 * S], own + np.float32(0.01), atol=1e-6)
    assert sum(r.get("kind") == batch_product_output.TWO_WAY_MOVE for r in door.receipt()["rain_relocations"]) == 1


def test_a_real_reset_is_still_refused(tmp_path):
    zero, early, own, fed, move = _frames()

    def ready(name):
        collector = _collector(tmp_path / name)
        collector._record_rain(D01, 0, zero)
        collector._record_rain(D01, 900 * S, early)
        return collector

    outside = fed.copy()
    outside[0, 0] = 0.5                                   # a total that fell outside the child's new window
    with pytest.raises(ValueError, match="cumulative precipitation reset.*min_change_mm=-0\\.5,.*two-way nest moves"):
        ready("outside")._record_rain(D01, 1200 * S, outside, relocations=[move])
    deeper = fed.copy()
    deeper[2, 6] = 0.1                                    # fell by more than the move replaced there
    with pytest.raises(ValueError, match="cumulative precipitation reset.*cells=1, min_change_mm=-0\\.0[45]"):
        ready("deeper")._record_rain(D01, 1200 * S, deeper, relocations=[move])
    later = ready("later")
    later._record_rain(D01, 1200 * S, fed, relocations=[move])
    again = fed.copy()
    again[2, 6] = 0.2                                     # inside the window, but at a tick with no move
    with pytest.raises(ValueError, match="cumulative precipitation reset.*cells=1, min_change_mm=-0\\.0[45]"):
        later._record_rain(D01, 1500 * S, again, relocations=[move])
    off = _move([(6, 6)], [0.1], serial="d02-g2-t1500000000")
    with pytest.raises(ValueError, match="feedback window lies off this member grid"):
        later._record_rain(D01, 1800 * S, fed, relocations=[move, off])


def test_an_hour_across_a_move_is_the_rain_that_fell(tmp_path):
    """1 h QPF and the run total across move 1, as the collector differences them (cumulative minus earlier)."""
    zero, early, own, fed, move = _frames()
    collector = _collector(tmp_path)
    collector._record_rain(D01, 0, zero)
    after = fed.copy()
    after[2, 6] += np.float32(0.05)                       # the nest's own rain after the move
    history = collector._record_rain(D01, 3600 * S, after, relocations=[move])
    hour = history[3600 * S] - history[0]
    assert hour.min() >= 0
    assert hour[2, 6] == pytest.approx(0.45, abs=1e-6)    # 0.4 of the parent's own, then 0.05 of the nest's
    assert (after - zero)[2, 6] == pytest.approx(0.30, abs=1e-6)   # the counters' difference, lower by 0.15
    assert hour[4, 6] == pytest.approx(5.5646e-05)        # not the hole the counters leave
    assert (history[3600 * S] - history["initial"])[3, 6] == pytest.approx(0.0, abs=1e-7)


@requires_netcdf_writer_bridge
def test_the_carry_survives_a_collector_resume_and_is_not_applied_twice(tmp_path):
    zero, early, own, fed, move = _frames()
    owner = _collector(tmp_path)
    owner._record_rain(D01, 0, zero)
    owner._record_rain(D01, 900 * S, early)
    owner._record_rain(D01, 1200 * S, fed, relocations=[move])
    rows = owner.receipt()["rain_relocations"]
    owner.save_resume()
    owner.product_consumer.close()
    resumed = _collector(tmp_path, resume=True)
    resumed.restore_resume()
    try:
        assert resumed.receipt()["rain_relocations"] == rows
        history = resumed._record_rain(D01, 1500 * S, fed, relocations=[move])  # the engine restored its record
        np.testing.assert_allclose(history[1500 * S], own, atol=1e-7)
        assert resumed.receipt()["rain_relocations"] == rows
    finally:
        resumed.product_consumer.close()


def _parent_state(rain):
    return SimpleNamespace(physics=SimpleNamespace(fields={}, rainc=None), _scratch={"mp_rainnc": rain},
                           _streamed_domain=None)


def test_the_engine_records_what_a_moves_feedback_replaces_on_the_cells_newly_inside():
    from woof.core.nest import NestCoupler
    from woof.core.nest_interp import register_nest
    from woof.core.nest_rain_relocation import (CARRY_ATTRIBUTE, begin_move_capture, carry_attributes, decode_carry,
                                                 header_rows, ledger, restore_rows)

    def reg(i, j):
        return register_nest(nri=3, nrj=3, i_parent_start=i, j_parent_start=j, child_nx=18, child_ny=18,
                             parent_nx=12, parent_ny=12, wrapper="bdy")

    rain = np.arange(144, dtype=np.float32).reshape(12, 12) / 100
    parent = SimpleNamespace(state=_parent_state(rain), cfg=SimpleNamespace(grid_id=1))
    node = SimpleNamespace(parent=parent, clock=SimpleNamespace(elapsed_seconds=1200.0),
                           cfg=SimpleNamespace(grid_id=2, i_parent_start=3, j_parent_start=3,
                                               run=SimpleNamespace(spec_zone=1)))
    coupler = SimpleNamespace(feedback=1, registrations={"m": reg(3, 3)}, child_node=node, placement_generation=0)
    NestCoupler.remember_rain_window(coupler)
    assert coupler._rain_window_before_move == (3, 6, 3, 6)          # 0-based i 3..6, j 3..6
    node.cfg.i_parent_start, node.cfg.j_parent_start = 5, 4
    coupler.registrations, coupler.placement_generation = {"m": reg(5, 4)}, 1
    capture = begin_move_capture(coupler, node)
    before = rain.copy()
    rain[4:8, 5:9] = 0.25                                            # the feedback: the nest's mean over its window
    entry = capture.commit()
    assert coupler._rain_window_before_move is None and begin_move_capture(coupler, node) is None
    cells = set(zip(entry["j"].tolist(), entry["i"].tolist()))
    assert cells == {(j, i) for j in range(4, 8) for i in range(5, 9) if not (j <= 6 and i <= 6)}
    np.testing.assert_allclose(entry["replaced_mm"], before[entry["j"], entry["i"]] - 0.25, atol=1e-6)
    assert entry["feedback_window"] == [5, 8, 4, 7] and entry["elapsed_us"] == 1200 * S
    assert ledger(parent.state) == (entry,)
    attributes = carry_attributes(parent.state, (12, 12))
    head, flat_cells, mm = decode_carry(attributes)
    assert head["ny"] == 12 and head["nx"] == 12 and head["cells"] == len(cells) == flat_cells.size
    flat = dict(zip(flat_cells.tolist(), mm.tolist()))
    assert flat[7 * 12 + 8] == pytest.approx(float(before[7, 8] - 0.25), abs=1e-6)
    restored = SimpleNamespace()
    restore_rows(restored, json.loads(json.dumps(header_rows(parent.state))))
    assert carry_attributes(restored, (12, 12)) == attributes and CARRY_ATTRIBUTE == "GPUWM_RAIN_RELOCATION_CARRY"


def test_a_long_moving_run_keeps_every_carry_attribute_under_the_hdf5_message_limit():
    """The wet case's third move carried 2,265 cells, and one JSON attribute passed HDF5's 65,535-byte compact
    message, so the history writer stopped the run; a run of many moves through rain carries tens of thousands."""
    from woof.core.nest_rain_relocation import LEDGER_ATTR, carry_attributes, decode_carry
    rng = np.random.default_rng(3)
    ny, nx = 400, 400
    entries = []
    for move in range(40):
        flat = rng.choice(ny * nx, 760, replace=False)
        entries.append({"serial": f"d02-g{move}", "child_grid_id": 2, "elapsed_us": move * 900 * S,
                        "i_parent_start": 10 + move, "j_parent_start": 10, "fields": ["RAINNC"],
                        "j": (flat // nx).astype(np.int32), "i": (flat % nx).astype(np.int32),
                        "replaced_mm": rng.uniform(0.01, 40, flat.size).astype(np.float32)})
    state = SimpleNamespace(**{LEDGER_ATTR: entries})
    attributes = carry_attributes(state, (ny, nx))
    assert len(attributes) > 3
    assert max(len(text.encode()) for text in attributes.values()) < 65535
    head, cells, mm = decode_carry(attributes)
    expected = np.zeros(ny * nx)
    for entry in entries:
        np.add.at(expected, entry["j"].astype(np.int64) * nx + entry["i"], entry["replaced_mm"].astype(np.float64))
    np.testing.assert_allclose(mm, expected[cells].astype(np.float32))
    assert set(cells.tolist()) == set(np.flatnonzero(expected).tolist()) and head["moves"] == 40


def test_a_one_way_nest_and_a_grid_with_no_move_record_nothing():
    from woof.core.nest import NestCoupler
    from woof.core.nest_rain_relocation import carry_attributes, header_rows
    coupler = SimpleNamespace(feedback=0)
    NestCoupler.remember_rain_window(coupler)
    assert getattr(coupler, "_rain_window_before_move", None) is None
    plain = _parent_state(np.zeros((4, 4), np.float32))
    assert carry_attributes(plain, (4, 4)) is None and header_rows(plain) is None


def test_the_carry_does_not_cut_a_parents_history_series_at_each_move():
    """The carry attributes change at every move; as series identity they split d01 into one series per placement,
    and the wet case's 1 h QPF at F001 and F002 drew nothing."""
    from woof.render import _history_identity_attribute
    from woof.core.nest_rain_relocation import CARRY_ATTRIBUTE
    assert not _history_identity_attribute(CARRY_ATTRIBUTE)
    assert not _history_identity_attribute(CARRY_ATTRIBUTE + "_0001")
    assert _history_identity_attribute("I_PARENT_START") and _history_identity_attribute("GPUWM_RUN_ID")
