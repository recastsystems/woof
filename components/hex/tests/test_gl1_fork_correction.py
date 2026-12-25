# SPDX-License-Identifier: Apache-2.0
"""GL1 on the hour-engine line: GF-Li's mid-level plume takes each column's own spacing in correct mode (the default).

The fork tests `dx_loc(its) < 4.5e3`, the spacing of the row's first column, and applies the answer to every column;
MPAS calls the scheme with one row per rank. THE BREAKAGE THESE TESTS PREVENT: on a variable mesh the partition's first
cell deciding for every column (on gdaq a 96 km cell keeps the plume on over the 3 km zone), a group launch that skips
or repeats a column, the correction leaking into exact mode (which must stay the native single launch), or a future
source reading the row word anywhere but that one test (then the two groups would change more than the decision)."""
import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import cu_gfl_bf6a4b0 as gfl
from woof.hex.mpasphys.rrfs import driver_gfl_bf6a4b0 as drv
from woof.hex.mpasphys.rrfs import fork_corrections as fc
from woof.hex.mpasphys.rrfs.driver_rrfs import route_namelist


def deck(**options):
    def value(v):
        return '.true.' if v is True else '.false.' if v is False else repr(v)
    return '&physics\n' + '\n'.join(f'{k}={value(v)}' for k, v in
                                    {'config_physics_suite': 'hrrrv5',
                                     'config_convection_scheme': 'cu_grell_freitas_li', **options}.items()) + '\n/'


def test_the_row_is_in_the_table_and_the_slot_declares_it():
    row = fc.FORK_CORRECTIONS["GL1"]
    assert row["slot"] == "convection" and row["schemes"] == ("cu_grell_freitas_li",) and row["carried_by"] == ()
    assert gfl.CORRECTIONS == ("CF1", "GL1", "GL2", "WB6")
    seen = {}

    class Registry:
        def register(self, slot, scheme, backend, callback, *, corrections=()):
            seen[(slot, scheme, backend)] = tuple(corrections)
    gfl.register(Registry())
    assert seen == {("convection", "cu_grell_freitas_li", "hex-cuda"): ("CF1", "GL1", "GL2", "WB6")}


def test_correct_mode_applies_gl1_exact_mode_and_the_skip_list_do_not():
    correct = route_namelist(deck(), physics_mode="correct")
    assert str(correct.backends["convection"]) == "hex-cuda"
    assert "GL1" in correct.corrections and "TP6" in correct.corrections
    assert correct.receipt()["correct_mode"]["applied"].count("GL1") == 1
    assert "GL1" not in route_namelist(deck(), physics_mode="exact").corrections
    skipped = route_namelist(deck() + "\n&nhyd_model config_physics_correct_skip='GL1' /", physics_mode="correct")
    assert "GL1" not in skipped.corrections and "GL1" in skipped.correct_skip
    plain = route_namelist(deck(config_convection_scheme='off'), physics_mode="correct")
    assert "GL1" not in plain.corrections


def test_the_row_word_is_read_only_at_the_mid_level_test_and_the_launch_loops_over_positions():
    # The two-group launch is the correction only while the scheme reads the row word at the one spacing test.
    assert gfl._SCHEME_SOURCE.count("workspace.row_dx_first") == 1
    assert gfl._SCHEME_SOURCE.count("if (workspace.row_dx_first < 4.5e+3f)") == 1
    entry = gfl._lane_entry()
    assert "for(long long position=slot;position<ncol;position+=slots)" in entry
    assert "const long long column=order?(long long)order[position]:position;" in entry


def gdaq_like(n=4000, seed=3):
    """A variable mesh's spacings: a 3 km zone, a ring, a 96 km rest, shuffled (cell 0 coarse, as on gdaq)."""
    rng = np.random.default_rng(seed)
    dx = np.concatenate([np.full(n // 4, 3000.0), rng.uniform(3000, 12000, n // 4), np.full(n - n // 2, 96000.0)])
    dx = rng.permutation(dx).astype(np.float32)
    dx[0] = 96000.0
    return dx


def test_each_column_runs_once_in_the_group_of_its_own_spacing_in_the_order_given():
    dx = gdaq_like()
    n = dx.size
    order = np.random.default_rng(5).permutation(n).astype(np.int32)
    for given in (None, order):
        (nf, fine, wf), (nc, coarse, wc) = drv.spacing_groups(dx, n, given)
        assert nf + nc == n and fine.size == nf and coarse.size == nc
        assert np.array_equal(np.sort(np.concatenate([fine, coarse])), np.arange(n))
        assert (dx[fine] < 4.5e3).all() and (dx[coarse] >= 4.5e3).all()
        assert wf.shape == (1,) and wf.dtype == np.float32 and wf[0] < 4.5e3
        assert wc.shape == (1,) and wc.dtype == np.float32 and wc[0] >= 4.5e3
        reference = np.arange(n) if given is None else given
        rank = np.empty(n, int)
        rank[reference] = np.arange(n)
        assert (np.diff(rank[fine]) > 0).all() and (np.diff(rank[coarse]) > 0).all()


def test_a_mesh_on_one_side_of_4_5_km_keeps_the_single_native_launch():
    for dx in (np.full(500, 3000.0, np.float32), np.full(500, 15000.0, np.float32),
               np.linspace(4500.0, 96000.0, 500).astype(np.float32)):
        assert drv.spacing_groups(dx, dx.size) is None


class Call:
    def __init__(self, corrections, density):
        self.corrections = corrections
        self.options = {"config_pbl_scheme": "bl_mynn"}
        self.pools = {"mesh": {"meshDensity": density}}


def test_the_slot_launches_once_in_exact_mode_and_twice_in_correct_mode_on_a_variable_mesh(monkeypatch):
    calls = []

    def record(args, **kw):
        calls.append(kw)
        return {"diagnostics": None}
    monkeypatch.setattr(gfl, "launch_columns", record)
    dx = gdaq_like(1200)
    n = dx.size
    args = {"dxcell": dx}
    density = np.ones(n)
    drv.launch(args, Call(frozenset(), density), n, 59)
    assert len(calls) == 1 and calls[0]["row_dx_first"][0] == dx[0] == 96000.0 and "positions" not in calls[0]
    calls.clear()
    drv.launch(args, Call(frozenset({"GL1", "TP6"}), density), n, 59)
    assert [c["positions"] for c in calls] == [int((dx < 4.5e3).sum()), int((dx >= 4.5e3).sum())]
    assert calls[0]["row_dx_first"][0] < 4.5e3 <= calls[1]["row_dx_first"][0]
    assert all(c["ncol"] == n for c in calls)
    calls.clear()
    uniform = np.full(n, 3000.0, np.float32)
    drv.launch({"dxcell": uniform}, Call(frozenset({"GL1"}), np.ones(n)), n, 59)
    assert len(calls) == 1 and "positions" not in calls[0]


def test_a_group_launch_needs_an_order_within_the_session():
    with pytest.raises(ValueError, match="group launch"):
        gfl.launch_columns({}, ncol=10, nz=59, pbl_scheme="bl_mynn", row_dx_first=None, positions=4)
