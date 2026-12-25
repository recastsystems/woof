"""Explicit layout trials must preserve the complete RK driver and history."""
from dataclasses import replace

import numpy as np
import pytest

from conftest import requires_gpu


@pytest.mark.parametrize("selection", ("unknown", "innermost"))
def test_layout_trial_rejects_an_unknown_selection_before_binding(selection):
    """``innermost`` among them: its advection differed from single runs in the last place, and it was removed."""
    from woof.ensemble.batch_dycore import prepare_dry_step
    with pytest.raises(ValueError, match="layout_trial"):
        prepare_dry_step(None, layout_trial=selection)


def _state(count, *, km_opt, diff6, terrain=True, mapped=True):
    import cupy as cp
    from test_ensemble_batch_dycore_gpu import _prepared
    from woof.ensemble.batch_state import BatchedDomainState, SHARED_STATE_CANDIDATES
    inputs, specs, slots = _prepared(count, terrain=terrain, mapped=mapped, order=5,
                                    emdiv=0.01, km_opt=km_opt, diff6=diff6)
    shared = tuple(sorted(SHARED_STATE_CANDIDATES & inputs[0].arrays.keys()))
    available, _ = cp.cuda.runtime.memGetInfo()
    state = BatchedDomainState.from_prepared(
        inputs, array_module=cp, available_bytes=available, shared_fields=shared,
        scratch_slots=slots, extra_specs=specs)
    return state, inputs


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("count", (1, 4, 10, 20, 40))
@pytest.mark.parametrize("km_opt,diff6", ((1, 0), (1, 2), (4, 2)))
@pytest.mark.parametrize("family", (False, True))
def test_complete_trial_rk_words_match_independent_scalar(count, km_opt, diff6, family, monkeypatch):
    import cupy as cp
    from woof.core import dycore
    from woof.core.device_inventory import state_array_shapes
    from woof.ensemble.batch_dycore import prepare_dry_step
    from woof.ensemble import batch_bookkeeping
    from woof.wrf_exact import ENABLED
    from test_ensemble_batch_bigstep_gpu import _scalar_state
    if ENABLED and count > 1:
        pytest.skip("strict full graph needs its existing helper/face qualification")
    state, inputs = _state(count, km_opt=km_opt, diff6=diff6)
    for name in dycore._TENDENCIES:
        getattr(state, name).fill(-19.5)
    zero_rows = []
    original_bookkeeping = batch_bookkeeping.prepare_bookkeeping
    def observe(pairs, **options):
        pairs = tuple(pairs)
        if options.get("zero"):
            zero_rows.append(tuple(value[1].data.ptr for value in pairs))
        return original_bookkeeping(pairs, **options)
    monkeypatch.setattr(batch_bookkeeping, "prepare_bookkeeping", observe)
    step = prepare_dry_step(state, layout_trial="outermost", advection_family=family)
    if count == 1:
        assert step.trial_receipt["effective"] == "original_n1"
        assert not zero_rows
    else:
        excluded = {"rth_t", "ru_t", "rv_t", "rw_t"}
        expected_rows = tuple(getattr(state, name).data.ptr for name in dycore._TENDENCIES if name not in excluded)
        assert zero_rows == [expected_rows]
        assert set(step.trial_receipt["fused_zero_fields"]) == excluded
    step()
    cp.cuda.get_current_stream().synchronize()
    warmed_live_bytes = cp.get_default_memory_pool().used_bytes()
    allocated = []
    original_allocator = cp.cuda.get_allocator()
    def observed_allocator(nbytes):
        allocated.append(int(nbytes))
        return original_allocator(nbytes)
    with cp.cuda.using_allocator(observed_allocator):
        step()
    cp.cuda.get_current_stream().synchronize()
    if count > 1:
        assert not allocated, ("warmed trial step allocated CUDA temporaries", allocated)
        assert cp.get_default_memory_pool().used_bytes() == warmed_live_bytes
    for member_index, member in enumerate(inputs):
        ordinary = replace(member, arrays={name: member.arrays[name]
                                           for name in state_array_shapes(member.cfg)})
        scalar = _scalar_state(ordinary)
        dycore.step(scalar, member.cfg, acoustic=True)
        dycore.step(scalar, member.cfg, acoustic=True)
        for name in state_array_shapes(member.cfg):
            actual = cp.asnumpy(state.member_view(name, member_index)).view(np.uint32)
            expected = cp.asnumpy(getattr(scalar, name)).view(np.uint32)
            assert actual.tobytes() == expected.tobytes(), (
                km_opt, diff6, member_index, name, int(np.count_nonzero(actual != expected)))
        assert state.elapsed_seconds == scalar.elapsed_seconds
    assert state.clock["step_count"] == 2
    assert state.clock["ticks"] == 2 * state.clock["step_ticks"]


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("count", (1, 4, 10, 20, 40))
@pytest.mark.parametrize("family", (False, True))
def test_complete_trial_history_bytes_match_scalar(count, family, tmp_path):
    import cupy as cp
    from woof.core import dycore
    from woof.core.device_inventory import state_array_shapes
    from woof.ensemble.batch_dycore import member_domain_view, prepare_dry_step
    from woof.io import nc_writer_bridge
    from woof.io.wrfout import WrfoutWriter, state_frame
    from woof.wrf_exact import ENABLED
    from test_ensemble_batch_bigstep_gpu import _scalar_state
    if ENABLED and count > 1:
        pytest.skip("strict full graph needs its existing helper/face qualification")
    reason = nc_writer_bridge.unavailable_reason()
    if reason is not None:
        pytest.fail("Rust history writer is required for this output proof: " + reason)
    state, inputs = _state(count, km_opt=1, diff6=0)
    cfg = state.cfg
    advance = prepare_dry_step(state, layout_trial="outermost", advection_family=family)
    advance()
    cp.cuda.get_current_stream().synchronize()
    valid_time = "2026-10-02_00:00:03"
    attrs = {"START_DATE": "2026-10-02_00:00:00", "DT": np.float32(cfg.dt)}
    def write(path, view):
        fields = state_frame(view, include_diagnostic_pressure=True)
        with WrfoutWriter(path, nx=cfg.nx, ny=cfg.ny, nz=cfg.nz, dx=cfg.dx, dy=cfg.dy,
                          global_attrs=attrs, field_schema=fields, engine="rust") as writer:
            writer.write_frame(valid_time, fields)
    for member_index, member in enumerate(inputs):
        ordinary = replace(member, arrays={name: member.arrays[name]
                                           for name in state_array_shapes(cfg)})
        scalar = _scalar_state(ordinary)
        dycore.step(scalar, cfg, acoustic=True)
        batch_file = tmp_path / f"trial-{member_index}.nc"
        scalar_file = tmp_path / f"scalar-{member_index}.nc"
        write(batch_file, member_domain_view(state, member_index))
        write(scalar_file, scalar)
        assert batch_file.read_bytes() == scalar_file.read_bytes(), member_index
