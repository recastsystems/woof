"""The random factor adds no water and no heat to a closed globe.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.15): SPPT multiplies what the physics gives the air by 1+r and leaves the ground's
evaporation as it is, so a member makes or loses water and heat. Over a globe nothing evens that out: the guard against
too moist air refuses more moistening than drying, and one draw of the pattern leans to one side.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_the_closed_kernels_add_no_water_and_no_heat_in_all(tmp_path):
    compiler = shutil.which("g++")
    if not sys.platform.startswith("linux") or compiler is None:
        pytest.skip("the host build of the CUDA source needs Linux and g++")
    source = Path(__file__).with_name("stochastic_closure.cpp")
    built = subprocess.run([compiler, "-std=c++17", "-O2", str(source), "-o", str(tmp_path / "closure")],
                           capture_output=True, text=True, timeout=300)
    assert built.returncode == 0, built.stderr
    run = subprocess.run([str(tmp_path / "closure")], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stdout + run.stderr
    said = json.loads(run.stdout)
    # Open, the leaning pattern adds a tenth and more of all it moves; closed, nothing beyond the rounding of 32 bits.
    assert min(abs(value) for value in said["open"]) > 0.1
    assert max(abs(value) for value in said["closed"]) < 1e-6
    assert said["largest_factor"] < 2 and said["open_gap"] < 2e-6


@pytest.mark.parametrize("limited", [False, True])
def test_only_a_closed_mesh_is_closed(limited):
    from woof.hex.stochastic import StochasticPhysics
    physics = SimpleNamespace(limited=limited, level_mass=np.ones(3, "f4"))
    assert StochasticPhysics.closes(physics, True) is (not limited)
    assert StochasticPhysics.closes(physics, False) is False        # no water field: nothing to close


@pytest.mark.gpu
def test_a_member_on_a_globe_keeps_the_globe_s_water_and_heat_on_the_card():
    if os.environ.get("HEX_STOCHASTIC_GPU_TESTS") != "1":
        pytest.skip("set HEX_STOCHASTIC_GPU_TESTS=1 only on a mutex-granted card")
    cp = pytest.importorskip("cupy")
    from woof.hex.stochastic import StochasticPhysics
    from test_stochastic import tetrahedron
    mesh, _edges = tetrahedron()
    levels, cells, edges = 12, mesh.n_cells, mesh.n_edges
    random = np.random.default_rng(3)
    z = np.linspace(0, 16000, levels + 1, dtype="f4")[:, None] * np.ones((1, cells), "f4")
    vertical = SimpleNamespace(zgrid=z, n_vert_levels=levels, zz=np.ones((levels, cells), "f4"), rdzw=1 / np.diff(z[:, 0]))
    physics = StochasticPhysics(mesh, vertical, dict(sppt=True, skeb=False, member=2, sppt_scales=[[0.8, 2e6, 21600, 53]],
                                                     logit=True))
    height = np.arange(levels, dtype="f4")[:, None]
    rho = (1.15 * np.exp(-height / 6) * np.ones((1, cells))).astype("f4")
    q = (0.004 * np.exp(-height) * random.uniform(0.6, 1, (levels, cells))).astype("f4")
    moist = 1 + 461.6 / 287 * q
    state = SimpleNamespace(rho=cp.asarray(rho), rho_theta=cp.asarray((rho * (299 + 4 * height) * moist).astype("f4")),
                            scalars=cp.asarray(q[None]))
    heat, water = (random.normal(0.3, 1, (levels, cells)) * scale * rho for scale in (1e-4, 1e-7))
    # Dry air: the guard against too moist air stays out of it (test_the_closed_kernels has it in play).
    held = SimpleNamespace(rho_theta=cp.asarray(heat.astype("f4")), rho_u=cp.zeros((levels, edges), "f4"),
                           scalars=cp.asarray(water.astype("f4")[None]))
    before = held.rho_theta.get().astype("f8"), held.scalars[0].get().astype("f8")
    physics.apply(held, state=state, rho_edge=cp.ones((levels, edges), "f4"), normal_velocity=cp.ones((levels, edges), "f4"),
                  time_seconds=0.0, dt=60.0, names=["qv"])
    weight = np.diff(z, axis=0) * np.asarray(mesh.arrays["areaCell"])[None]
    added = held.scalars[0].get() - before[1]
    dry = (299 + 4 * height) * np.ones((1, cells))
    exner = (287.0 * state.rho_theta.get().astype("f8") / 1e5) ** (287 / 717.5)
    warmed = exner * (held.rho_theta.get() - before[0] - 461.6 / 287 * dry * added) / moist
    for part in (added, warmed):
        assert np.abs(part).max() > 0 and abs((weight * part).sum()) < 2e-6 * (weight * np.abs(part)).sum()


@pytest.mark.gpu
def test_a_member_with_local_steps_gives_back_in_the_next_macro_what_the_last_one_added():
    """Classes of cells step at their own times, so no one step knows the whole globe's sum: the shares of one macro are
    given back in the next, and a restart carries them."""
    if os.environ.get("HEX_STOCHASTIC_GPU_TESTS") != "1":
        pytest.skip("set HEX_STOCHASTIC_GPU_TESTS=1 only on a mutex-granted card")
    cp = pytest.importorskip("cupy")
    from woof.hex.stochastic import LtsStochasticPhysics
    from test_stochastic import tetrahedron
    nec, eoc = np.full(4, 3, "i4"), np.array([[0, 1, 2], [0, 3, 4], [1, 3, 5], [2, 4, 5]], "i4")
    mesh, _edges = tetrahedron(edgesOnCell=eoc, nEdgesOnCell=nec)
    levels = 6
    z = np.linspace(0, 9000, levels + 1, dtype="f4")[:, None] * np.ones((1, 4), "f4")
    vertical = SimpleNamespace(zgrid=z, n_vert_levels=levels, zz=np.ones((levels, 4), "f4"), rdzw=1 / np.diff(z[:, 0]))
    layouts = [SimpleNamespace(cell_l2g=np.array([0, 1, 2, 3]), edge_l2g=np.arange(6), n_owned_cells=2, n_owned_edges=5),
               SimpleNamespace(cell_l2g=np.array([2, 3, 0, 1]), edge_l2g=np.arange(6)[::-1].copy(), n_owned_cells=2,
                               n_owned_edges=1)]
    config = dict(sppt=True, skeb=False, member=2, sppt_scales=[[0.8, 2e6, 21600, 53]], logit=True)

    def macro(physics, start):
        """One macro of 120 s: the first class in two steps, the second in one; the water added to the globe."""
        added = 0.0
        physics.begin_macro(start, 120.0)
        for index, dt in ((0, 60.0), (0, 60.0), (1, 120.0)):
            own = layouts[index].cell_l2g[:2]
            ones = cp.ones((levels, 4), "f4")
            held = SimpleNamespace(rho_theta=ones * cp.float32(1e-4), rho_u=cp.zeros((levels, 6), "f4"),
                                   scalars=cp.full((1, levels, 4), 1e-8, "f4"))
            state = SimpleNamespace(rho=ones, rho_theta=ones * cp.float32(300), scalars=cp.full((1, levels, 4), 1e-3, "f4"))
            physics.apply(index, held, state=state, rho_edge=cp.ones((levels, 6), "f4"),
                          normal_velocity=cp.ones((levels, 6), "f4"),
                          time_seconds=start + physics.class_elapsed[index], dt=dt, names=["qv"])
            added += dt * float((held.scalars[0][:, :2].get().astype("f8") - 1e-8).sum())
            assert len(own) == 2
        physics.end_macro()
        return added

    physics = LtsStochasticPhysics(mesh, vertical, config, layouts)
    first, second = macro(physics, 0.0), macro(physics, 120.0)
    # The pattern moves on by a tenth of its size in 120 s of its 6 h, and only that is left over.
    assert abs(first) > 0 and abs(second) < 0.2 * abs(first)
    saved = physics.snapshot(device=False)
    again = LtsStochasticPhysics(mesh, vertical, config, layouts)
    again.restore(saved)
    assert macro(again, 240.0) == macro(physics, 240.0)
