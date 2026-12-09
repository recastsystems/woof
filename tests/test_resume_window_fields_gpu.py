"""A resumed run equals the uninterrupted run in every NWP window field.

One domain on card 0, from the repository's ranks gate fixture with the WRF
4.7.1 NWP diagnostics on and a one-minute history interval, stepped the way
the forecast executor steps it: ``refresh_model_time`` around ``dycore.step``,
reflectivity due on history steps, and after each frame the writer's read of
the reflectivity handoff and its window reset.  The uninterrupted arm writes
a checkpoint; a fresh arm restores it and steps on; at the next frame every
carrier must be byte-identical (the storm-following consumer windows aside,
which no ordinary checkpoint carries), REFD_MAX, UP_HELI_MAX, W_UP_MAX, W_DN_MAX,
WSPD10MAX, W_MEAN, GRPL_MAX and the hail planes included.

The breakage this prevents, seen on the plain 3 km HRRR-route case with the
published 3.0.11 wheels: resumed from a checkpoint written AT a history frame,
the first frame after the resume held a different REFD_MAX (5,045 words, up to
33.29 dBZ), because the checkpoint did not carry the reflectivity the window
reads between frames.  A resume in the middle of an interval was already exact
(the window had folded the frame's reflectivity before the checkpoint); it is
tested here so it stays exact.
"""
from dataclasses import replace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

#: dt 6 s and a 60 s history interval: frames after steps 10 and 20.
DT = 6.0
FRAME_STEPS = 10


def _config():
    from tilestream.ranks_gate import config
    return replace(config(nx=96, ny=80, nz=12, rung="mynn"), nwp_diagnostics=1,
                   output_interval_s=60.0, dt=DT)


def _storm(state):
    """Rain in the lowest levels, so reflectivity is high at the first frame
    and lower at the next one as it falls out."""
    import cupy as cp
    nz, ny, nx = state.qr.shape
    y, x = cp.mgrid[0:ny, 0:nx]
    disk = ((y - ny // 2) ** 2 + (x - nx // 2) ** 2) < (min(nx, ny) // 5) ** 2
    for k in range(min(nz, 6)):
        state.qr[k][disk] = cp.float32(3e-3)
        state.nr[k][disk] = cp.float32(2e4)


class _Arm:
    def __init__(self, cfg, *, restart_from=None, clock_from=None):
        from woof.ingest.lateral_bc import bind_lateral_boundary_clock
        from woof.io import restart
        from tilestream.ranks_gate import _clock, fixture
        self.cfg = cfg
        self.state, _ = fixture(cfg)
        self.clock = _clock(cfg)
        self.history_ticks = int(round(cfg.output_interval_s * self.clock.tick_den))
        bind_lateral_boundary_clock(self.state, self.clock)
        if restart_from is None:
            _storm(self.state)
        else:
            restart.restore_restart(restart_from, self.state, cfg)
            # The executor reseeds its clock from the checkpoint header.
            for name, value in clock_from.items():
                setattr(self.clock, name, value)

    def clock_snapshot(self):
        return {name: getattr(self.clock, name)
                for name in ("ticks", "step_count", "dtbc_fp32", "step_ticks", "dt_fp32")}

    def step(self, count):
        from woof.core import dycore
        from woof.core.refl import consume_refl_10cm
        from woof.core.state import refresh_model_time
        from woof.core.uh_diag import reset_up_heli_max
        clock = self.clock
        for _ in range(count):
            clock.step_ticks = int(round(DT * clock.tick_den))
            clock.dt_fp32 = np.float32(DT)
            if clock.lbc_reset_due():
                clock.mark_force()
            clock.prepare_step()
            due = (clock.ticks + clock.step_ticks) % self.history_ticks == 0
            refresh_model_time(self.state, clock, kernel_launch=True)
            dycore.step(self.state, self.cfg, refl_10cm_due=due)
            clock.advance()
            refresh_model_time(self.state, clock)
            if due:
                # The history frame reads the handoff, then the writer resets
                # the windows it owns (woof.runtime).
                consume_refl_10cm(self.state)
                reset_up_heli_max(self.state)

    def carriers(self):
        import cupy as cp
        from woof.core import streaming
        return {key: cp.asnumpy(value)
                for key, value in streaming.streamed_store_inventory()(self.state).items()}

    def close(self):
        from woof.core import dycore
        dycore.reset_wrf_cfl_recording()


WINDOWS = ("scratch/refd_max", "scratch/up_heli_max", "scratch/w_up_max",
           "scratch/w_dn_max", "scratch/wspd10max", "scratch/w_mean",
           "scratch/grpl_max", "scratch/hail_maxk1", "scratch/hail_max2d")


def _resume_and_compare(tmp_path, checkpoint_step):
    from woof.io import restart
    cfg = _config()
    whole = _Arm(cfg)
    try:
        whole.step(checkpoint_step)
        path = restart.write_restart(tmp_path / "checkpoint.npz", whole.state, cfg)
        clock = whole.clock_snapshot()
        held = whole.carriers()["scratch/refl_10cm"][0]
        whole.step(2 * FRAME_STEPS - checkpoint_step)
        reference = whole.carriers()
    finally:
        whole.close()
    resumed = _Arm(cfg, restart_from=path, clock_from=clock)
    try:
        resumed.step(2 * FRAME_STEPS - checkpoint_step)
        split = resumed.carriers()
    finally:
        resumed.close()
    return reference, split, held


def _differing(reference, other):
    """Members that differ, apart from the storm-following consumer windows.

    Those (``uh_diag.is_tracker_window_slot``) mean "maximum since the
    nest-lifecycle consumer last looked": an ordinary checkpoint does not
    carry them and a resume starts them empty, by design
    (``restart.CARRIED_SCRATCH_SLOTS``).  This domain has no such consumer and
    no history frame writes them.
    """
    from woof.core.uh_diag import is_tracker_window_slot
    return sorted(key for key in reference
                  if not is_tracker_window_slot(key.partition("/")[2])
                  and (key not in other
                       or np.asarray(reference[key]).tobytes()
                       != np.asarray(other[key]).tobytes()))


def test_resume_at_a_history_frame_keeps_the_reflectivity_window(tmp_path):
    reference, split, held = _resume_and_compare(tmp_path, FRAME_STEPS)
    window = reference["scratch/refd_max"]
    now = reference["scratch/refl_10cm"][0]
    # The case is only a test if the first frame's reflectivity still sets the
    # window at the second frame somewhere.
    assert np.any((held > now) & (held > 0) & (window == held)), (
        "the first frame's reflectivity never sets the second frame's REFD_MAX")
    assert "scratch/refd_max" not in _differing(reference, split), (
        "resumed at a history frame, REFD_MAX at the next frame differs from the "
        "uninterrupted run: the checkpoint did not carry the reflectivity the "
        "window reads on the first step after the frame")
    assert _differing(reference, split) == []
    for key in WINDOWS:
        assert key in reference, key


def test_resume_mid_interval_keeps_every_window(tmp_path):
    reference, split, _ = _resume_and_compare(tmp_path, FRAME_STEPS + 3)
    assert _differing(reference, split) == []
    for key in WINDOWS:
        assert key in reference, key
