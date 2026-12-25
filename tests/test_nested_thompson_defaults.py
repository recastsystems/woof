"""A nested run with a Thompson scheme is priced and steps on the default settings.

THE BREAKAGE THIS PREVENTS: binary32 Thompson keeps the cloud water before its fallout in a work plane of its own.
When it became the default, that plane had no lifetime row, and every nested run with a Thompson scheme stopped in its
memory estimate with a KeyError before its first step.
"""
from __future__ import annotations

from dataclasses import replace

import pytest
from conftest import requires_gpu

from woof import fp32, numerics
from woof.core import arwen_plus, preflight as pf, regional_speed as rs

SLOT = "mp_cloud_before_fast"


@pytest.fixture(autouse=True)
def _a_forecasts_door(monkeypatch):
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setattr(fp32, "_HELD", [])
    for name in (*rs.RECORDED_ENVS, fp32.ENV, arwen_plus.ENV, *arwen_plus.PARTS, "GPUWM_WRF_EXACT", "GPUWM_NUMERICS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "1")


def _tree(scheme, *, steps=2, nx=64, child=24):
    from tilestream import test_moving_nest as moving, test_nest_executor as executor
    parent = moving.parent_cfg(nx=nx, ny=nx, nz=24, dt=6., cu_physics=0, mp_physics=scheme, moist_cq=True)
    return parent, replace(executor.experiment(parent, moving.child_cfg(parent, nx=child, ny=child), steps=steps),
                           run_seconds=6. * steps)


@pytest.mark.parametrize("scheme", [8, 28])
def test_the_memory_estimate_of_a_nested_thompson_run_completes(scheme):
    _, exp = _tree(scheme)
    assert rs.requested_by("WOOF_THOMPSON_F32") == rs.BY_DEFAULT
    assert SLOT in pf.scratch_slot_registry(exp.root.run, n_lbc_intervals=2), "the default draws the plane"
    assert SLOT in pf.shared_scratch_arena_shapes(exp.domains)
    assert pf.estimate_experiment(exp) is not None


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("feedback", [0, 1])
def test_a_nested_thompson_run_steps_the_same_with_shared_and_private_work_planes(monkeypatch, feedback):
    """The row says the plane may be shared between the domains: the forecast must not read what the other one left."""
    import cupy as cp
    from woof.core.model import execute_experiment
    from woof.core.state import build_shared_scratch_arena
    from tilestream import test_moving_nest as moving, test_nest_executor as executor

    monkeypatch.setattr(executor, "I_PARENT_START", 21)
    monkeypatch.setattr(executor, "J_PARENT_START", 21)
    parent_cfg, exp = _tree(8, steps=4)
    boundaries = moving.domain_boundaries(parent_cfg, seconds=60.)

    def run(shared):
        parent, geo = moving.build_parent(parent_cfg, boundaries=boundaries, warmup=0)
        model = executor.assemble(exp, parent, geo.grid, feedback=feedback)
        nodes = (model.root, model.node(2))
        if shared:
            arena = build_shared_scratch_arena(exp.domains)
            for node in nodes:
                node.state._scratch_arena = arena
        if feedback:
            executor.initial_feedback(model)
        assert execute_experiment(model, validate_state=True, pool_trim_per_period=False).steps > 0
        planes = [node.state.scratch((node.cfg.run.ny, node.cfg.run.nx), SLOT) for node in nodes]
        assert (planes[0].data.ptr == planes[1].data.ptr) == shared
        return [{name: cp.asnumpy(getattr(node.state, name)) for name in ("u", "v", "w", "thp", "qv", "qc", "qr")}
                for node in nodes]

    private, shared = run(False), run(True)
    for domain, (a, b) in enumerate(zip(private, shared), start=1):
        for name in a:
            assert a[name].tobytes() == b[name].tobytes(), f"d{domain:02d} {name}"
