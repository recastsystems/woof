"""The rain and snow of an open output period go through a move (the RRFS suites' prec_acc_c, prec_acc_nc, snow_acc_nc).

THE BREAKAGE THIS PREVENTS: these sums live with the output diagnostics, not in a pool the move carries.  The new mesh
began each one again at zero, so its frame at the move's own time held one step's rain in place of the period's, and a
period the move fell into lost the rain before it."""
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import moving_mpi_v842 as ranks
from woof.hex.mpasphys import moving_v842 as mv
from woof.hex.mpasphys.rrfs.output_diagnostics_rrfs import ForkOutputDiagnostics
from test_moving_surface_totals import two_meshes
from test_mpasphys_mpi_v842 import partitions

NAMES = ForkOutputDiagnostics.period_totals
START = datetime(2026, 12, 15)


class Mesh(ForkOutputDiagnostics):
    """One mesh's output diagnostics with NumPy in CuPy's place: rain falls each step, frames come every ``every`` steps.

    The order of a step's calls, the reset and the hand-over are the forecast's own code."""

    def __init__(self, rain, every, *, first=0, hold=True):
        self.cp = SimpleNamespace(asarray=np.asarray, asnumpy=np.array)
        self.rain, self.every, self.first = rain, every, first
        self.buffers = {('diag', name): np.zeros(len(rain)+1, np.float32) for name in NAMES}
        self.halo = self.pending = self.last_step = self._resume = None
        self.updates, self.acoustic, self.frames, self._period_resume = 0, {}, {}, {}
        self.hold_period_totals, self._shown_totals = hold, (None, {})
        self.convective = SimpleNamespace(reset=self.reset, compute=lambda: None)
        self.isobaric = SimpleNamespace(compute=lambda: None)
        self.utils = SimpleNamespace(window_closes=lambda name: (self.step + self.first) % self.every == 0,
                                     stream_inclusion_count=lambda name, direction: 1)
        self.accumulates = False

    def views(self):
        return ()

    def reset(self):
        for name in NAMES:
            if self.utils.window_closes(name):
                self.buffers['diag', name][...] = 0

    def _update_convective(self):
        for k, name in enumerate(NAMES):
            self.buffers['diag', name][:-1] += (k+1)*self.rain

    def to(self, step):
        """The run from its first frame (step 0) to ``step``; every step here is one the output is asked at."""
        for self.step in range(0 if self.last_step is None else self.last_step+1, step+1):
            self.before_write(step=self.step, when=START + timedelta(minutes=self.step))
            if self.step == 0 or self.utils.window_closes(''):
                self.frames[self.step] = {name: self.buffers['diag', name][:-1].copy() for name in NAMES}
                self.after_snapshot()
        return self


@pytest.fixture(autouse=True)
def one_card(monkeypatch):
    monkeypatch.setattr('woof.hex.mpasphys.resident_output_diagnostics_v842.shared_card_memory', lambda: False)


def test_a_period_that_ends_at_the_move_shows_the_same_rain_on_the_new_mesh():
    weights, _, _ = two_meshes()
    old = Mesh(np.arange(8, dtype=np.float32), 6).to(12)
    carried = mv.carry_period_totals(old.period_total_state(), weights, 8)
    new = Mesh(np.ones(8, np.float32), 6)
    assert mv.hand_on_period_totals(carried, new) == sorted(NAMES)
    new.to(6)
    for name in NAMES:
        shown, first = old.frames[12][name], new.frames[0][name]
        assert (shown*weights.source_area).sum() == pytest.approx((first*weights.target_area).sum(), rel=2e-7)
        np.testing.assert_allclose(first, weights.intensive(shown.astype(float)), rtol=1e-6)
        # the next period holds its own six steps and nothing of the one before
        np.testing.assert_allclose(new.frames[6][name], 6.*(1+NAMES.index(name)))


def test_a_period_the_move_falls_into_keeps_the_rain_before_it():
    weights, _, _ = two_meshes()
    old = Mesh(np.arange(8, dtype=np.float32), 6).to(9)                       # three steps into its second period
    carried = mv.carry_period_totals(old.period_total_state(), weights, 8)
    new = Mesh(np.ones(8, np.float32), 6, first=9)
    mv.hand_on_period_totals(carried, new)
    new.to(3)
    for k, name in enumerate(NAMES, 1):
        before = weights.intensive(3.*k*np.arange(8.))
        np.testing.assert_allclose(new.frames[0][name], before, rtol=1e-6)
        np.testing.assert_allclose(new.frames[3][name], before+3*k, rtol=1e-6)


def test_a_period_the_old_mesh_closed_does_not_go_into_the_next_one():
    old = Mesh(np.ones(8, np.float32), 6).to(12)
    new = Mesh(np.ones(8, np.float32), 6, first=1)                             # its first frame closes no period
    mv.hand_on_period_totals(mv.carry_period_totals(old.period_total_state(), None, 8), new)
    assert not new.to(0).frames[0]['prec_acc_nc'].any()


def test_a_run_that_does_not_move_keeps_no_copy():
    still = Mesh(np.ones(8, np.float32), 6, hold=False).to(12)
    session = SimpleNamespace(output_streams=SimpleNamespace(diagnostics=still))
    assert still._shown_totals == (None, {}) and mv.period_total_state(session) is None
    assert mv.period_total_state(SimpleNamespace()) is None                    # a suite without these sums


def test_ranks_and_classes_cut_and_join_the_sums_by_their_own_cells():
    parts = partitions()
    words = np.arange(4, dtype=np.float32)+10
    whole = {'prec_acc_nc': (words, True), 'prec_acc_c': (2*words, False)}
    cut = ranks.project_restored_words(dict(restored={}, window=None, surface_service=None, period_totals=whole),
        SimpleNamespace(fields=[], dimensions=dict(nCells=4, nEdges=4, nVertices=4)), parts)
    pieces = []
    for part, piece in zip(parts, cut):
        took = {}
        rank = ranks.DistributedMoving.__new__(ranks.DistributedMoving)
        rank._period_totals = piece['period_totals']
        assert rank.restore_period_totals(SimpleNamespace(resume_period_totals=took.update)) == sorted(whole)
        assert rank.restore_period_totals(SimpleNamespace(resume_period_totals=took.update)) == []      # once
        np.testing.assert_array_equal(took['prec_acc_nc'][0], words[part.cell_l2g[:2]])
        # what the rank's own frame shows, halo and dummy words behind its owned cells
        pieces.append({name: (np.r_[value, 99., 99., 99.].astype(np.float32), closed)
                       for name, (value, closed) in took.items()})
    joined = ranks.assemble_period_totals(pieces, parts)
    assert joined['prec_acc_nc'][1] is True and joined['prec_acc_c'][1] is False
    for name, (value, _) in whole.items():
        np.testing.assert_array_equal(joined[name][0][:4], value)
    assert ranks.assemble_period_totals([None, None], parts) is None


def test_a_class_hands_on_its_own_cells():
    from woof.hex.mpasphys.lts_v842 import ClassMoving
    klass = ClassMoving.__new__(ClassMoving)
    klass._class_resume, klass._own, klass._period_totals = False, None, {'prec_acc_c': (np.ones(3), False)}
    klass._inner = SimpleNamespace(restore_period_totals=lambda diagnostics: 'the route itself')
    took = {}
    assert klass.restore_period_totals(SimpleNamespace(resume_period_totals=took.update)) == ['prec_acc_c']
    assert klass.restore_period_totals(None) == 'the route itself'
    klass._class_resume, klass._own = True, SimpleNamespace(restore_period_totals=lambda diagnostics: 'its own seal')
    assert klass.restore_period_totals(None) == 'its own seal'
