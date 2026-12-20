"""Two ranks on one card against one card, in the forecast executor's step order.

Each test runs the resident reference and the same domain split over two ranks
on card 0 through the repository's ranks gate fixture, and drives both the way
``woof.core.model`` does: the resident state takes its clock and its NWP step
counter from ``refresh_model_time``; the ranked domain takes the step counter
from ``scalars["_nwp_itimestep"]`` and its clock from ``impose_clock``.

The breakages these tests prevent, each seen on the plain 3 km HRRR-route
case with the published 3.0.11 wheels:

* W_MEAN differed in every word between one card and two ranks: the ranks
  derived the NWP window step from ``elapsed / dt``, which under an adaptive
  clock is not the step count, so they divided the accumulation on other steps.
* the split checkpoint held zeros for UP_HELI_MAX and the PSD hail planes: the
  history-frame reset read the native-NWP mark off the domain's unstepped state
  and zeroed windows the native package resets itself on the next step.
* the split checkpoint had no ``radiation/o33d_grid``, and a split run refused
  to resume from a one-card checkpoint because it carries that member.
"""
from dataclasses import replace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

#: Steps 1-5 at dt 6 s, then dt 4 s. A one-minute history interval makes the
#: W_MEAN window 10 steps at dt 6 and 15 at dt 4, and after the change
#: ``elapsed / dt + 1`` runs three steps ahead of the step count, so the two
#: rules divide on different steps (12 against 15) inside 16 steps.
STEPS = 16


def _config():
    from tilestream.ranks_gate import config
    return replace(config(nx=96, ny=80, nz=12, rung="mynn"), nwp_diagnostics=1,
                   output_interval_s=60.0, dt=6.0)


def _live(cfg, index):
    return cfg if index < 5 else replace(cfg, dt=4.0)


class _Arms:
    """The resident reference and a two-rank split of it, stepped together."""

    def __init__(self, cfg):
        from woof.core import streaming
        from woof.core.devices import DeviceOptions
        from woof.ingest.lateral_bc import bind_lateral_boundary_clock
        from tilestream.ranks_gate import _clock, fixture, make_ranked
        self.cfg = cfg
        self.state, self.bundle = fixture(cfg)
        self.resident_clock, self.ranked_clock = _clock(cfg), _clock(cfg)
        bind_lateral_boundary_clock(self.state, self.resident_clock)
        self.options = DeviceOptions(count=2, ids=(0, 0))
        self.decision = streaming.ranked_decision(cfg, self.options)
        self.streamed = make_ranked(self.bundle, cfg, self.decision, self.options,
                                    self.ranked_clock, "threads")
        self.live = cfg

    @property
    def run(self):
        return self.streamed.tiled_run

    def step(self, nsteps):
        from woof.core import dycore
        from woof.core.state import refresh_model_time
        for index in range(nsteps):
            live = self.live = _live(self.cfg, index)
            for clock in (self.resident_clock, self.ranked_clock):
                clock.step_ticks = int(round(live.dt * clock.tick_den))
                clock.dt_fp32 = np.float32(live.dt)
                if clock.lbc_reset_due():
                    clock.mark_force()
                clock.prepare_step()
            # woof.core.model on_step, resident domain.
            refresh_model_time(self.state, self.resident_clock, kernel_launch=True)
            dycore.step(self.state, live)
            # The same step on the ranked domain, in model.py's order.
            self.streamed.scalars["_nwp_itimestep"] = self.ranked_clock.step_count + 1
            self.streamed.impose_clock(float(self.ranked_clock.elapsed_seconds_fp32))
            self.streamed(None, live)
            for clock in (self.resident_clock, self.ranked_clock):
                clock.advance()
            refresh_model_time(self.state, self.resident_clock)
            self.streamed.impose_clock(float(self.ranked_clock.elapsed_seconds))

    def resident(self):
        import cupy as cp
        from woof.core import streaming
        return {key: cp.asnumpy(value)
                for key, value in streaming.streamed_store_inventory()(self.state).items()}

    def close(self):
        from woof.core import dycore
        self.run.close()
        dycore.reset_wrf_cfl_recording()


def _differing(reference, split):
    return sorted(key for key in reference
                  if np.asarray(reference[key]).tobytes() != np.asarray(split[key]).tobytes())


def test_ranked_w_mean_divides_on_the_domain_step():
    arms = _Arms(_config())
    try:
        arms.step(STEPS)
        reference, split = arms.resident(), arms.run.store
        assert np.any(reference["scratch/w_mean"] != 0), "W_MEAN never accumulated"
        assert "scratch/w_mean" not in _differing(reference, split), (
            "two ranks divided W_MEAN on other steps than one card: the ranks did not "
            "take the domain's NWP step counter")
        assert _differing(reference, split) == []
        assert [getattr(tile, "_nwp_itimestep", None) for tile in arms.run.tiles] == [STEPS] * 2
    finally:
        arms.close()


def test_ranked_history_reset_leaves_the_native_windows():
    from woof.core.uh_diag import reset_up_heli_max
    from tilestream import harness
    cfg = _config()
    arms = _Arms(cfg)
    try:
        arms.step(STEPS)
        # The forecast's own domain state on the ranked road: prepared, linked
        # to its slabs, never stepped (woof.core.devices_runtime).
        corpse, _ = harness.make_physics_state(
            cfg, 4242, geography=harness.make_geography(cfg, terrain=True, periodic_faces=False))
        corpse._streamed_domain = arms.streamed
        # What the history writer runs after each full frame (woof.runtime).
        reset_up_heli_max(arms.state)
        reset_up_heli_max(corpse)
        reference, split = arms.resident(), arms.run.store
        windows = ("scratch/up_heli_max", "scratch/hail_maxk1", "scratch/hail_max2d")
        assert np.any(reference["scratch/up_heli_max"] != 0), "no helicity window to keep"
        zeroed = [key for key in windows if key in reference
                  and np.any(reference[key] != 0) and not np.any(split[key] != 0)]
        assert zeroed == [], (
            f"the split's history reset zeroed {zeroed}, which the native NWP package "
            "resets itself and one card keeps until then")
        assert _differing(reference, split) == []
    finally:
        arms.close()


def test_ranked_checkpoint_carries_the_domain_ozone_and_resumes_a_one_card_checkpoint(tmp_path):
    from woof.io import restart
    arms = _Arms(_config())
    try:
        arms.step(STEPS)
        one = restart.write_restart(tmp_path / "one.npz", arms.state, arms.live)
        two = arms.streamed.write_restart(tmp_path / "two.npz", arms.live).path
        _, one_members = restart._load_restart(one, with_arrays=True)
        header, two_members = restart._load_restart(two, with_arrays=True)
        assert "radiation/o33d_grid" in one_members, "the reference holds no ozone grid"
        assert sorted(set(one_members) - set(two_members)) == [], \
            "the split checkpoint is missing members the one-card checkpoint carries"
        assert sorted(set(two_members) - set(one_members)) == []
        assert _differing(one_members, two_members) == []

        # A split run resumes the one-card checkpoint, and its own next
        # checkpoint (no step between) carries the same members, ozone included.
        from tilestream.ranks_gate import make_ranked
        arms.run.close()
        arms.streamed = make_ranked(arms.bundle, arms.live, arms.decision, arms.options,
                                    arms.ranked_clock, "threads")
        arms.streamed.restore_restart(one, arms.live)
        again = arms.streamed.write_restart(tmp_path / "again.npz", arms.live).path
        _, again_members = restart._load_restart(again, with_arrays=True)
        assert sorted(set(again_members) ^ set(one_members)) == []
        assert _differing(one_members, again_members) == []
    finally:
        arms.close()


def test_a_restored_ozone_grid_is_uploaded_on_the_stream_that_copies_it(tmp_path):
    """A split run that resumes and writes a checkpoint before its next radiation call.

    The restored field waits in host memory, so the checkpoint uploads it first.  The
    upload went out on the default stream and the copy into the checkpoint on the slab's
    compute stream, so on a busy card the copy overtook the upload and the file held
    whatever the memory held before.  Work queued on the default stream makes that certain.
    """
    import cupy as cp
    from woof.io import restart
    arms = _Arms(_config())
    try:
        arms.step(STEPS)
        one = restart.write_restart(tmp_path / "one.npz", arms.state, arms.live)
        _, stored = restart._load_restart(one, with_arrays=True)
        expected = np.array(stored["radiation/o33d_grid"])
        assert np.any(expected != 0)
        arms.streamed.restore_restart(one, arms.live)
        arms.run.sync_all()
        busy = cp.ones((4096, 4096), dtype=cp.float32)
        with cp.cuda.Stream(null=True) as default:
            for _ in range(400):
                busy = cp.sin(busy)
            assert not default.done, "the default stream finished before the checkpoint was asked for"
            members = arms.run.restart_only_members()
        assert members["radiation/o33d_grid"].tobytes() == expected.tobytes()
    finally:
        arms.close()
