"""One card, ``[tiles] store = "device"``: its history frame and its checkpoint.

``store = "device"`` is a documented ``[tiles]`` value: the domain store stays
on the card (it is the resident state's own arrays) and only the stepping is
tiled.  The history frame is assembled off the store by
``tilestream.output.StoreFrame``, whose derived rows combine the store's
prognostic members with the host base state of ``DomainSetup``.

The breakages these tests prevent, each seen on the plain 3 km HRRR-route
case with the published 3.0.11 wheels and
``--tiles '{"mode":"on","store":"device"}'``:

* the run stopped at its first history frame:
  ``derive_t: np.add(thb3, thp, out=out)`` raised
  ``TypeError: Unsupported type <class 'numpy.ndarray'>`` (host ``thb``,
  device ``thp``); ``P``, ``PSFC``, the dry ``T``, the ocean rows and the
  firebrand row mix the store with host arrays the same way.  The analysis
  frame (step 0, before any step has stashed a reflectivity) is that frame,
  and ``use_theta_m = 1`` takes the dry ``T`` row (``derive_dry_t`` with
  ``state/qv``);
* an output-due step on a device store stashed its reflectivity with
  ``np.asarray`` of a device array, which raises;
* once frames were written, the first checkpoint raised the same way
  (``restart_stream.prepare_streamed_restart``), and a restore could not
  write a device member (``np.copyto``).

The same ``np.asarray`` stands in the runtime door's per-step ``swdown``
peak (``streaming.domain_field_max``), held here too.

Each test runs the same prepared domain three ways from the ranks gate
fixture -- resident, tiled with a host store, tiled with a device store,
four tiles through two buffers -- and drives the tiled arms the way
``woof.core.model`` does (clock imposed before and after each step).
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

STEPS = 6
MORE = 3
DT = 6.0
THETA_INPUTS = ("T", "THM", "P", "PSFC")


def _config():
    from tilestream.ranks_gate import config
    return replace(config(nx=96, ny=80, nz=12, rung="mynn"), nwp_diagnostics=1,
                   output_interval_s=60.0, dt=DT, radt_minutes=0.1,
                   use_adaptive_time_step=False)


class _Arm:
    """One prepared domain, stepped resident (``store=None``) or tiled."""

    def __init__(self, cfg, store):
        from woof.core import streaming
        from woof.ingest.lateral_bc import bind_lateral_boundary_clock
        from tilestream.ranks_gate import _clock, fixture
        self.cfg = cfg
        self.state, _ = fixture(cfg)
        self.clock = _clock(cfg)
        bind_lateral_boundary_clock(self.state, self.clock)
        self.streamed = None
        if store is None:
            from woof.core.dycore import step
            self.stepper = step
        else:
            options = streaming.StreamingOptions(mode="on", tile_nx=48, tile_ny=40,
                                                 nbuffers=2, store=store)
            node = SimpleNamespace(parent=None, cfg=SimpleNamespace(grid_id=1))
            self.streamed = self.stepper = streaming.make_stepper(
                self.state, cfg, options, build=streaming.prepared_domain_builder(node))
            assert self.streamed.tiled_run is not None
            assert len(self.streamed.tiled_run.tiles) == 2

    def advance_clock(self, nsteps):
        """Move the calendar alone (a resumed run starts at its checkpoint)."""
        from woof.core.state import refresh_model_time
        for _ in range(nsteps):
            self._prepare()
            self.clock.advance()
        refresh_model_time(self.state, self.clock)

    def _prepare(self):
        clock = self.clock
        clock.step_ticks = int(round(DT * clock.tick_den))
        clock.dt_fp32 = np.float32(DT)
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()

    def step(self, nsteps, *, refl_last=True):
        from woof.core.state import refresh_model_time
        for index in range(nsteps):
            due = refl_last and index == nsteps - 1
            self._prepare()
            refresh_model_time(self.state, self.clock, kernel_launch=True)
            if self.streamed is not None:
                self.streamed.scalars["_nwp_itimestep"] = self.clock.step_count + 1
                self.streamed.impose_clock(self.state.elapsed_seconds)
            self.stepper(self.state, self.cfg, refl_10cm_due=due)
            self.clock.advance()
            refresh_model_time(self.state, self.clock)
            if self.streamed is not None:
                self.streamed.impose_clock(self.state.elapsed_seconds)

    def fields(self):
        """The history frame's rows, as host arrays."""
        import cupy as cp
        if self.streamed is None:
            from woof.io.wrfout import _device_state_frame
            return {name: cp.asnumpy(value) for name, value in
                    _device_state_frame(self.state, include_diagnostic_pressure=True).items()}
        return self.streamed.history_fields(state=self.state)

    def frame(self):
        """The history frame, as host arrays, and the stashed reflectivity."""
        import cupy as cp
        from woof.core.refl import consume_refl_10cm
        fields = self.fields()
        refl = consume_refl_10cm(self.state)
        return fields, (cp.asnumpy(refl) if not isinstance(refl, np.ndarray) else np.array(refl))

    def close(self):
        from woof.core import dycore
        run = None if self.streamed is None else self.streamed.tiled_run
        if run is not None and not run.closed:
            run.close()
        dycore.reset_wrf_cfl_recording()


def _differing(reference, other, names):
    return sorted(name for name in names
                  if np.asarray(reference[name]).tobytes() != np.asarray(other[name]).tobytes())


def _members(path):
    from woof.io import restart
    _, members = restart._load_restart(path, with_arrays=True)
    return members


def _same_frames(one, host, device):
    """The device-store frame is all host arrays and equals the host-store
    frame, and the resident frame on every row both carry."""
    assert [name for name, value in device.items()
            if not isinstance(value, np.ndarray)] == []
    assert list(device) == list(host)
    assert _differing(host, device, host) == []
    shared = [name for name in device if name in one]
    assert set(THETA_INPUTS) & set(shared), "the frame derives none of T, P, PSFC"
    assert _differing(one, device, shared) == []


def test_device_store_analysis_frame_is_the_host_store_frame():
    """The frame at step 0, the real case's first frame, before any step has
    stashed a reflectivity: 3.0.11 stopped here at ``derive_t``."""
    cfg = _config()
    arms = [_Arm(cfg, None), _Arm(cfg, "host"), _Arm(cfg, "device")]
    try:
        one, host, device = (arm.fields() for arm in arms)
        _same_frames(one, host, device)
    finally:
        for arm in arms:
            arm.close()


def test_device_store_theta_m_frame_is_the_host_store_frame():
    """``use_theta_m = 1``: the dry ``T`` row (``derive_dry_t``, ``state/qv``).

    No step is reflectivity-due, so the frame is the first thing that reads
    the store off the card (the reflectivity stash is held by the tests
    below)."""
    cfg = replace(_config(), use_theta_m=1)
    arms = [_Arm(cfg, None), _Arm(cfg, "host"), _Arm(cfg, "device")]
    try:
        for arm in arms:
            arm.step(STEPS, refl_last=False)
        one, host, device = (arm.fields() for arm in arms)
        assert "T" in device and "T" in one
        _same_frames(one, host, device)
    finally:
        for arm in arms:
            arm.close()


@pytest.mark.parametrize("store", ["host", "device"])
def test_tiled_solve_end_temperature_is_dry_under_theta_m(store):
    """The solve-end ``T`` snapshot a tiled run keeps is WRF's dry history T.

    Strict numerics (``GPUWM_WRF_EXACT=1``) primes ``scratch/wrf_history_t`` and
    the frame writes it as ``T``.  The ranked road's hook wrote the dry
    potential temperature under ``use_theta_m = 1``; the tiled road's wrote
    the moist one, so a strict ``[tiles]`` run with ``use_theta_m = 1`` wrote
    another ``T`` than the resident run in every frame.  The run's own
    post-step hook is called here on each stepped buffer with the slot primed
    by hand, so it is held in default numerics too (priming it before the
    sweep would put a member in the buffers that the store does not hold).
    """
    import contextlib

    import cupy as cp
    cfg = replace(_config(), use_theta_m=1)
    arm = _Arm(cfg, store)
    try:
        run = arm.streamed.tiled_run
        arm.step(STEPS, refl_last=False)
        run.drain()
        for tile in run.tiles:
            tile.scratch(tuple(tile.thp.shape), "wrf_history_t")[...] = 0
            run.post_step_hook(tile, None, 0, contextlib.nullcontext())
            cp.cuda.Device().synchronize()
            held = cp.asnumpy(tile.existing_scratch("wrf_history_t"))
            dry = cp.asnumpy(tile.total_theta() - np.float32(300.0))
            moist = cp.asnumpy(tile.thp)
            assert held.tobytes() != moist.tobytes()
            assert held.tobytes() == dry.tobytes()
    finally:
        arm.close()


def test_device_store_history_frame_is_the_host_store_frame(tmp_path):
    """The device-store frame is written, and is the host-store frame byte for byte."""
    from tilestream.output import file_var_digests, write_frame
    cfg = _config()
    arms = [_Arm(cfg, None), _Arm(cfg, "host"), _Arm(cfg, "device")]
    try:
        for arm in arms:
            arm.step(STEPS)
        (one, one_refl), (host, host_refl), (device, device_refl) = (
            arm.frame() for arm in arms)
        # A host frame: every row a host array the writer borrows.
        assert [name for name, value in device.items()
                if not isinstance(value, np.ndarray)] == []
        assert list(device) == list(host)
        assert _differing(host, device, host) == []
        assert set(THETA_INPUTS) & set(device), "the frame derives none of T, P, PSFC"
        # ... and the resident frame, on every row both carry.
        shared = [name for name in device if name in one]
        assert set(THETA_INPUTS) & set(shared)
        assert _differing(one, device, shared) == []
        # The reflectivity the output-due step stashed.
        assert np.count_nonzero(device_refl) > 0
        assert device_refl.tobytes() == host_refl.tobytes() == one_refl.tobytes()
        # The per-step surface-radiation peak the runtime door reads off the store.
        from woof.core.streaming import domain_field_max
        peaks = [domain_field_max(arm.streamed or arm.stepper, arm.state, "fields/swdown",
                                  arm.state.physics.fields["swdown"]) for arm in arms]
        assert peaks[0] == peaks[1] == peaks[2], peaks
        # Through the writer: the two files hold the same variables, byte for byte.
        when = "2026-12-03_12:00:36"
        paths = [write_frame(tmp_path / f"{tag}.nc", frame, cfg, when)
                 for tag, frame in (("host", host), ("device", device))]
        assert file_var_digests(paths[0]) == file_var_digests(paths[1])
    finally:
        for arm in arms:
            arm.close()


def test_device_store_checkpoint_resumes_to_the_uninterrupted_frame(tmp_path):
    """The device-store checkpoint is the host-store one, and resumes exactly."""
    cfg = _config()
    host, device = _Arm(cfg, "host"), _Arm(cfg, "device")
    resumed = None
    try:
        for arm in (host, device):
            arm.step(STEPS)
            arm.frame()
        host_path = host.streamed.write_restart(tmp_path / "host.npz", cfg).path
        device_path = device.streamed.write_restart(tmp_path / "device.npz", cfg).path
        written_host, written_device = _members(host_path), _members(device_path)
        assert sorted(set(written_host) ^ set(written_device)) == []
        assert _differing(written_host, written_device, written_host) == []

        # A fresh device-store run resumes the device checkpoint ...
        resumed = _Arm(cfg, "device")
        resumed.advance_clock(STEPS)
        resumed.streamed.restore_restart(device_path, cfg)
        again = _members(resumed.streamed.write_restart(tmp_path / "again.npz", cfg).path)
        assert _differing(written_device, again, written_device) == []
        # ... and steps on to the uninterrupted run's next frame.
        for arm in (device, resumed):
            arm.step(MORE)
        (straight, straight_refl), (back, back_refl) = device.frame(), resumed.frame()
        assert list(back) == list(straight)
        assert _differing(straight, back, straight) == []
        assert back_refl.tobytes() == straight_refl.tobytes()
    finally:
        for arm in (host, device) + (() if resumed is None else (resumed,)):
            arm.close()
