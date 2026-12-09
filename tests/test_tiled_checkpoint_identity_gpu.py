"""One card, tiled against resident: the checkpoint's members and its resumes.

Each test runs the resident reference and the same domain on the one-card
``[tiles]`` road (``tiles mode = "on"``, four tiles through two buffers, so a
buffer serves more than one window per sweep) from the ranks gate fixture, and
drives both the way ``woof.core.model`` does: the resident state takes its
clock and its NWP step counter from ``refresh_model_time``; the tiled domain
takes the step counter from ``scalars["_nwp_itimestep"]`` and its clock from
``impose_clock``.  The tree door selects this road by itself when a tree does
not fit the card, so ordinary forecasts reach it.

The breakages these tests prevent, each seen on the plain 3 km HRRR-route case
with the published 3.0.11 wheels and ``--tiles '{"mode":"on"}'``:

* the tiled checkpoint had no ``radiation/o33d_grid`` (legacy RRTMG's retained
  ozone field, which the resident checkpoint carries), and a tiled run refused
  to resume a resident checkpoint because it carries that member;
* the tiled checkpoint held zeros for UP_HELI_MAX and the PSD hail planes: the
  history-frame reset read the native-NWP mark off the domain's unstepped state
  and zeroed windows the native package resets itself on the next step;
* the final state digest left out the Davies weights (``scratch/lbc_weights_0``),
  which only the tile buffers make, with a host store and, through
  ``StreamedDomain.refresh_state``'s device branch, with a device store
  (``store = "device"``), so neither ever equalled the resident digest.
"""
from dataclasses import replace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

#: Steps 1-5 at dt 6 s, then dt 4 s, radiation on every step (radt 0.1 min).
STEPS = 16
OZONE = "radiation/o33d_grid"


def _config():
    from tilestream.ranks_gate import config
    return replace(config(nx=96, ny=80, nz=12, rung="mynn"), nwp_diagnostics=1,
                   output_interval_s=60.0, dt=6.0)


def _live(cfg, index):
    return cfg if index < 5 else replace(cfg, dt=4.0)


def _resident_state(cfg):
    """A freshly prepared resident domain, its boundaries bound to a clock."""
    from woof.ingest.lateral_bc import bind_lateral_boundary_clock
    from tilestream.ranks_gate import _clock, fixture
    state, bundle = fixture(cfg)
    clock = _clock(cfg)
    bind_lateral_boundary_clock(state, clock)
    return state, bundle, clock


class _Arms:
    """The resident reference and the same domain tiled on one card."""

    def __init__(self, cfg, store="host"):
        from woof.core import streaming
        from tilestream.ranks_gate import _clock
        self.cfg = cfg
        self.state, self.bundle, self.resident_clock = _resident_state(cfg)
        self.live = cfg
        #: The device store is the tiled domain's own state's arrays
        #: (streaming.attach), so that road keeps a second prepared state.
        self.tiled_state = None
        if store == "device":
            from types import SimpleNamespace
            self.tiled_state, _, self.tiled_clock = _resident_state(cfg)
            options = streaming.StreamingOptions(mode="on", tile_nx=48, tile_ny=40,
                                                 nbuffers=2, store="device")
            node = SimpleNamespace(parent=None, cfg=SimpleNamespace(grid_id=1))
            self.streamed = streaming.make_stepper(
                self.tiled_state, cfg, options, build=streaming.prepared_domain_builder(node))
            assert self.streamed.tiled_run is not None and not self.streamed.host_store
            return
        self.tiled_clock = _clock(cfg)
        self.decision = streaming.decide(
            cfg, streaming.StreamingOptions(mode="on", tile_nx=48, tile_ny=40))
        assert self.decision.stream and self.decision.road == "tiles"
        self.streamed = self.build(cfg)

    def build(self, cfg):
        from woof.core import streaming
        return streaming.store_domain_builder(self.bundle, clock=self.tiled_clock)(
            None, cfg, self.decision)

    @property
    def run(self):
        return self.streamed.tiled_run

    def step(self, nsteps):
        from woof.core import dycore
        from woof.core.state import refresh_model_time
        for index in range(nsteps):
            live = self.live = _live(self.cfg, index)
            for clock in (self.resident_clock, self.tiled_clock):
                clock.step_ticks = int(round(live.dt * clock.tick_den))
                clock.dt_fp32 = np.float32(live.dt)
                if clock.lbc_reset_due():
                    clock.mark_force()
                clock.prepare_step()
            refresh_model_time(self.state, self.resident_clock, kernel_launch=True)
            dycore.step(self.state, live)
            if self.tiled_state is not None:
                refresh_model_time(self.tiled_state, self.tiled_clock, kernel_launch=True)
            self.streamed.scalars["_nwp_itimestep"] = self.tiled_clock.step_count + 1
            self.streamed.impose_clock(float(self.tiled_clock.elapsed_seconds_fp32))
            self.streamed(self.tiled_state, live)
            for clock in (self.resident_clock, self.tiled_clock):
                clock.advance()
            refresh_model_time(self.state, self.resident_clock)
            if self.tiled_state is not None:
                refresh_model_time(self.tiled_state, self.tiled_clock)
            self.streamed.impose_clock(float(self.tiled_clock.elapsed_seconds))

    def resident(self):
        import cupy as cp
        from woof.core import streaming
        return {key: cp.asnumpy(value)
                for key, value in streaming.streamed_store_inventory()(self.state).items()}

    def close(self):
        from woof.core import dycore
        if self.run is not None and not self.run.closed:
            self.run.close()
        dycore.reset_wrf_cfl_recording()


def _members(path):
    from woof.io import restart
    _, members = restart._load_restart(path, with_arrays=True)
    return members


def _differing(reference, other):
    return sorted(key for key in reference
                  if np.asarray(reference[key]).tobytes() != np.asarray(other[key]).tobytes())


def test_tiled_checkpoint_carries_the_resident_members_and_ozone(tmp_path):
    from woof.io import restart
    arms = _Arms(_config())
    try:
        arms.step(STEPS)
        one = _members(restart.write_restart(tmp_path / "one.npz", arms.state, arms.live))
        tiled = _members(arms.streamed.write_restart(tmp_path / "tiled.npz", arms.live).path)
        assert OZONE in one, "the resident reference holds no ozone grid"
        assert np.count_nonzero(one[OZONE]) == one[OZONE].size
        assert sorted(set(one) - set(tiled)) == [], (
            "the tiled checkpoint is missing members the resident checkpoint carries")
        assert sorted(set(tiled) - set(one)) == []
        assert _differing(one, tiled) == []
    finally:
        arms.close()


def test_tiled_run_resumes_a_resident_checkpoint_and_the_reverse(tmp_path):
    from woof.io import restart
    arms = _Arms(_config())
    try:
        arms.step(STEPS)
        one_path = restart.write_restart(tmp_path / "one.npz", arms.state, arms.live)
        tiled_path = arms.streamed.write_restart(tmp_path / "tiled.npz", arms.live).path
        one, tiled = _members(one_path), _members(tiled_path)

        # A fresh tiled run resumes the resident checkpoint; its own next
        # checkpoint (no step between) carries the same members, ozone included.
        arms.run.close()
        arms.streamed = arms.build(arms.live)
        arms.streamed.restore_restart(one_path, arms.live)
        again = _members(arms.streamed.write_restart(tmp_path / "again.npz", arms.live).path)
        assert sorted(set(again) ^ set(one)) == []
        assert _differing(one, again) == []

        # A freshly prepared resident domain resumes the tiled checkpoint.
        fresh, _, _ = _resident_state(arms.cfg)
        restart.restore_restart(tiled_path, fresh, arms.live)
        back = _members(restart.write_restart(tmp_path / "back.npz", fresh, arms.live))
        assert sorted(set(back) ^ set(tiled)) == []
        assert _differing(tiled, back) == []
    finally:
        arms.close()


def test_tiled_history_reset_leaves_the_native_windows():
    from woof.core.uh_diag import reset_up_heli_max
    from tilestream import harness
    cfg = _config()
    arms = _Arms(cfg)
    try:
        arms.step(STEPS)
        # The forecast's own domain state on the store-direct road: prepared,
        # linked to its stepper, never stepped.
        corpse, _ = harness.make_physics_state(
            cfg, 4242, geography=harness.make_geography(cfg, terrain=True, periodic_faces=False))
        corpse._streamed_domain = arms.streamed
        reset_up_heli_max(arms.state)
        reset_up_heli_max(corpse)
        reference, tiled = arms.resident(), arms.run.store
        windows = ("scratch/up_heli_max", "scratch/hail_maxk1", "scratch/hail_max2d")
        assert np.any(reference["scratch/up_heli_max"] != 0), "no helicity window to keep"
        zeroed = [key for key in windows if key in reference
                  and np.any(reference[key] != 0) and not np.any(tiled[key] != 0)]
        assert zeroed == []
        assert _differing(reference, tiled) == []
    finally:
        arms.close()


@pytest.mark.parametrize("store", ["host", "device"])
def test_tiled_final_digest_is_the_resident_digest(store):
    from woof.state_digest import canonical_state_digest
    arms = _Arms(_config(), store)
    try:
        arms.step(STEPS)
        one = canonical_state_digest(arms.state, arms.resident_clock)
        tiled = arms.streamed.canonical_digest(arms.tiled_clock)

        def names(digest):
            return {member['name'] for member in digest['inventory']['members']}

        assert sorted(names(one) - names(tiled)) == [], (
            'the tiled digest leaves out members the resident digest hashes')
        assert sorted(names(tiled) - names(one)) == []
        assert tiled['sha256'] == one['sha256']
    finally:
        arms.close()


@pytest.mark.parametrize("store", ["host", "device"])
def test_tiled_refresh_gives_the_domain_state_the_resident_digest(store):
    # The road that keeps a resident domain state beside its tiles: the route
    # refreshes that never-stepped state from the store and digests it.  With
    # a device store that state's arrays are the store, and refresh_state
    # takes its early device branch.
    from woof.state_digest import canonical_state_digest
    arms = _Arms(_config(), store)
    try:
        arms.step(STEPS)
        one = canonical_state_digest(arms.state, arms.resident_clock)
        if store == "device":
            domain = arms.tiled_state
            arms.streamed.refresh_state()
        else:
            domain, _, _ = _resident_state(arms.cfg)
            arms.streamed.refresh_state(domain)
        tiled = canonical_state_digest(domain, arms.tiled_clock)

        def names(digest):
            return {member['name'] for member in digest['inventory']['members']}

        assert sorted(names(one) - names(tiled)) == [], (
            'the refreshed domain state leaves out members the resident digest hashes')
        assert sorted(names(tiled) - names(one)) == []
        assert tiled['sha256'] == one['sha256']
    finally:
        arms.close()
