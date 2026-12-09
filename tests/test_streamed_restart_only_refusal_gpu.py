"""A streamed restore refuses a restart-only member it cannot take before it writes anything.

Legacy RRTMG's ozone grid (``radiation/o33d_grid``) is restored by the stepper
itself, after the store (RankedRun/TiledRun.install_restart_only_members).
The breakage these tests prevent: the ranked road checked the member only at
that install, after ``ValidatedStreamedRestart.apply`` had written the store and
the clock, so a checkpoint whose ozone grid did not fit the run, or a run whose
radiation keeps no such grid, was refused with the store already half restored.
The resident reader refuses both at validation, and so does the streamed road.

Both roads on card 0, from the ranks gate fixture (legacy RRTMG, mynn rung):
two ranks on one card, and the one-card tiled road.  Each restores a
checkpoint of its own: one whose ozone grid is a column narrower than the
domain, and one carrying the grid into a stepper that names no restart-only
member (``restart_only_slots`` empty).
"""
import json
from dataclasses import replace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

OZONE = "radiation/o33d_grid"
STEPS = 4


def _config():
    from tilestream.ranks_gate import config
    return replace(config(nx=96, ny=80, nz=12, rung="mynn"), dt=6.0)


def _domain(road, cfg):
    from woof.core import streaming
    from woof.core.devices import DeviceOptions
    from tilestream.ranks_gate import _clock, fixture, make_ranked
    _, bundle = fixture(cfg)
    clock = _clock(cfg)
    import cupy as cp
    # Both roads step on card 0 (the fixture's device state).
    assert cp.cuda.runtime.getDeviceCount() > 0
    if road == "ranked":
        options = DeviceOptions(count=2, ids=(0, 0))
        return make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options), options,
                           clock, "threads"), clock
    decision = streaming.decide(
        cfg, streaming.StreamingOptions(mode="on", tile_nx=48, tile_ny=40))
    return streaming.store_domain_builder(bundle, clock=clock)(None, cfg, decision), clock


def _step(streamed, clock, cfg, nsteps):
    clock.step_ticks = int(round(cfg.dt * clock.tick_den))
    clock.dt_fp32 = np.float32(cfg.dt)
    for _ in range(nsteps):
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()
        streamed.scalars["_nwp_itimestep"] = clock.step_count + 1
        streamed.impose_clock(float(clock.elapsed_seconds_fp32))
        streamed(None, cfg)
        clock.advance()
        streamed.impose_clock(float(clock.elapsed_seconds))


def _snapshot(streamed):
    run = streamed.tiled_run
    run.drain()
    return ({key: np.array(value, copy=True) for key, value in run._home.items()},
            json.dumps(streamed.scalars, sort_keys=True, default=repr))


def _unchanged(streamed, before):
    run = streamed.tiled_run
    arrays, scalars = before
    changed = sorted(key for key, value in run._home.items()
                     if np.asarray(value).tobytes() != arrays[key].tobytes())
    return changed, json.dumps(streamed.scalars, sort_keys=True, default=repr) == scalars


def _rewrite_ozone(path, output, edit):
    from woof.io import restart
    with np.load(path, allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    header = json.loads(bytes(bytearray(payload[restart._HEADER_KEY])).decode("utf-8"))
    payload[OZONE] = np.ascontiguousarray(edit(payload[OZONE]))
    header["array_manifest"][OZONE]["shape"] = list(payload[OZONE].shape)
    payload[restart._HEADER_KEY] = np.frombuffer(json.dumps(header).encode("utf-8"),
                                                 dtype=np.uint8)
    with output.open("wb") as stream:
        np.savez(stream, **payload)
    return output


@pytest.mark.parametrize("road", ["ranked", "tiled"])
def test_streamed_restore_refuses_a_misshapen_ozone_grid_before_writing(road, tmp_path):
    from woof.core import dycore
    from tilestream.restart_stream import RestartRefused
    cfg = _config()
    streamed, clock = _domain(road, cfg)
    try:
        _step(streamed, clock, cfg, STEPS)
        path = streamed.write_restart(tmp_path / "own.npz", cfg).path
        bad = _rewrite_ozone(path, tmp_path / "narrow.npz", lambda grid: grid[:, :, :-1])
        _step(streamed, clock, cfg, 1)
        before = _snapshot(streamed)
        with pytest.raises(RestartRefused, match="o33d_grid"):
            streamed.restore_restart(bad, cfg)
        changed, scalars_kept = _unchanged(streamed, before)
        assert changed == [], f"a refused restore wrote {changed[:8]}"
        assert scalars_kept, "a refused restore moved the domain clock"
    finally:
        streamed.tiled_run.close()
        dycore.reset_wrf_cfl_recording()


@pytest.mark.parametrize("road", ["ranked", "tiled"])
def test_streamed_restore_refuses_ozone_the_stepper_cannot_take_before_writing(
        road, tmp_path, monkeypatch):
    from woof.core import dycore
    from tilestream.restart_stream import RestartRefused
    cfg = _config()
    streamed, clock = _domain(road, cfg)
    try:
        run = streamed.tiled_run
        assert run.restart_only_slots() == {
            OZONE: ((cfg.nz, cfg.ny, cfg.nx), np.dtype(np.float32))}
        _step(streamed, clock, cfg, STEPS)
        path = streamed.write_restart(tmp_path / "own.npz", cfg).path
        _step(streamed, clock, cfg, 1)
        # A stepper that names no restart-only member: what a run whose
        # radiation keeps no legacy RRTMG ozone grid reports.
        monkeypatch.setattr(run, "restart_only_slots", lambda: {})
        before = _snapshot(streamed)
        with pytest.raises(RestartRefused, match="keeps no legacy RRTMG ozone grid"):
            streamed.restore_restart(path, cfg)
        changed, scalars_kept = _unchanged(streamed, before)
        assert changed == [], f"a refused restore wrote {changed[:8]}"
        assert scalars_kept, "a refused restore moved the domain clock"
    finally:
        streamed.tiled_run.close()
        dycore.reset_wrf_cfl_recording()
