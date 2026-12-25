"""A forecast resumed on its own mesh keeps the sun where the run without a stop has it.

THE BREAKAGE THIS PREVENTS (to 0.7.14): a moving region on local time steps, stopped and resumed (a recovery, a stay on
its own mesh, ``moving run`` started again), took its physics clock from the seal but not the hour that clock began at.
Shortwave radiation ran ahead by the hours already forecast: two hours into a run, sunlit land got 97 W m-2 too much."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof.hex.mpasphys import checkpoint_v842 as checkpoint
from woof.hex.mpasphys.lts_v842 import ClassMoving

GMT = checkpoint.CLOCK_START_WORDS[0]


class Native:
    def __init__(self, hour):
        self.tables = {GMT: np.array(hour, np.float32)}
        self.scheme_state = {}

    def get_table(self, name):
        return self.tables[name], ()


@pytest.mark.parametrize("carried", [None, {"scheme_flags": {}, "clock_start": {}, "output_accumulators": None},
                                     {"scheme_flags": {}, "clock_start": {GMT: np.float32(21.5)}}])
def test_the_start_hour_goes_with_the_clock(carried):
    """21:30 plus 7 h: the resumed segment begins at 04:30 with 7 h on its clock, so the clock began at 21:30."""
    route = checkpoint.CheckpointRoute()
    route.origin_time, route.offset_seconds, route.resume_continues = "2026-01-15_21:30:00", 7*3600., True
    route.carrier = {"physics": {"manager_elapsed": "25200"} | ({} if carried is None else {"continuation": carried})}
    session = NS(native=Native(4.5))
    receipt = route.restore_continuation(session=session, diagnostics=None, dt=18.75)
    assert receipt["physics_seconds_offset"] == 25200.
    assert session.native.tables[GMT] == np.float32(21.5)


def test_after_a_move_the_clock_began_at_the_move():
    route = checkpoint.CheckpointRoute()
    route.origin_time, route.offset_seconds, route.resume_continues = "2026-01-15_00:00:00", 5*3600., True
    route.carrier = {"physics": {"manager_elapsed": "7200", "continuation": {"scheme_flags": {}, "clock_start": {}}}}
    session = NS(native=Native(5.))
    route.restore_continuation(session=session, diagnostics=None, dt=18.75)
    assert session.native.tables[GMT] == np.float32(3.)


def test_every_seal_of_the_rate_classes_carries_the_continuation():
    asked = []
    moving = ClassMoving.__new__(ClassMoving)
    moving.rate, moving.top, moving.base_dt, moving._own, moving._frame_snapshot = 1, 1, 18.75, None, None
    moving.comm = NS(Get_rank=lambda: 1, bcast=lambda value, root: (False, None))
    moving.route = NS(offset_seconds=0., control=object(), frame_seconds=1800., shock=True, receipt=dict, export_path="x")
    moving._snapshot = lambda *a, continuation=False: asked.append(continuation)
    values = dict(dt=18.75, session=None, dycore=None, columns=None, steps=192)
    moving.after_step(96, **values)
    moving._frame_snapshot = None
    moving.finish(step=100, **values)
    assert asked == [True, True]


def test_a_rate_class_takes_the_maxima_of_the_seal_on_all_its_columns():
    """The class's columns are its owned cells and the halo it also steps; HAILCAST's words have no buffer here."""
    from woof.hex.mpasphys.moving_mpi_v842 import project_restored_words
    carried = {"prec_acc_nc": np.arange(9, dtype=np.float32), "hailcast:dur": np.arange(9, dtype=np.float32)*60}
    column = np.array([5, 6, 7, 1, 2])                      # three owned cells and a halo of two
    solved = NS(cell_l2g=column, n_owned_cells=5, edge_l2g=np.arange(2), n_owned_edges=2, vertex_l2g=np.arange(2),
                n_owned_vertices=2)
    words = project_restored_words(dict(restored={}, window=None, surface_service=None, accumulators=carried),
                                   NS(fields=[], dimensions=dict(nCells=8, nEdges=2, nVertices=2)), [solved])[0]
    moving = ClassMoving.__new__(ClassMoving)
    moving.comm, moving.partitions = NS(Get_rank=lambda: 0), [NS(n_owned_cells=3)]
    moving._class_resume, moving._accumulators = False, words["accumulators"]
    taken = {}
    moving._own = NS(restore_continuation=lambda *, accumulators, **_: taken.update(accumulators))
    diagnostics = NS(buffers={("diag", "prec_acc_nc"): np.full(6, -1, np.float32)}, cp=NS(asnumpy=np.asarray))
    moving.restore_continuation(session=None, diagnostics=diagnostics, dt=18.75)
    np.testing.assert_array_equal(taken["prec_acc_nc"], [5, 6, 7, 1, 2, -1])
    np.testing.assert_array_equal(taken["hailcast:dur"], column*60)


def test_a_diagnostic_that_stopped_in_one_class_does_not_end_the_run_at_the_next_seal():
    """HAILCAST drops its words after an error and says that the forecast goes on: the seal then holds the others only."""
    from woof.hex.mpasphys.moving_mpi_v842 import assemble_continuation
    parts = [NS(cell_l2g=np.array(cells), n_owned_cells=2, _global_cells=4) for cells in ([0, 1], [2, 3])]
    rank = lambda *names: dict(scheme_flags={}, clock_start={}, output_accumulators={k: np.ones(3, np.float32) for k in names})
    for ranks in ([rank("prec_acc_nc", "hailcast:dur"), rank("prec_acc_nc")], [rank("prec_acc_nc"), rank("prec_acc_nc", "hailcast:dur")]):
        assert list(assemble_continuation(ranks, parts)["output_accumulators"]) == ["prec_acc_nc"]
