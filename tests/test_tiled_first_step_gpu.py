"""A [tiles] run's FIRST step is the resident run's, for every P3 scheme.

THE DEFECT.  P3 adjusts the start to saturation at WRF's ``it <= 1`` and
keeps that count on the state (``p3_itimestep``).  A tile buffer serves many
tiles in one sweep and kept the count between them, so every tile after a
buffer's first was taken for step two and skipped the adjustment.  On a 3 km
Plains storm case the tiled run left the resident one in the first step.

``tilestream.test_gate`` compares tiled and resident runs of fourteen physics
stacks and cannot see it: it takes one resident step before its start
snapshot, so none of its sweeps is a run's first.  Here nothing steps before
the snapshot.  The halves that need no card are in
``tests/test_p3_streamed_inventory.py``.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from conftest import requires_gpu

cp = pytest.importorskip("cupy")
pytestmark = [pytest.mark.gpu, requires_gpu]

NX, NY, NZ = 60, 52, 40


def tiled_against_resident(mp_physics, *, nsteps=2, tile=(20, 26), nbuffers=1, **options):
    """``(carriers that differ, resident counters, tiled counters)`` after
    ``nsteps`` from a start no scheme has stepped.  The resident run holds the
    RTE-RRTMGP chunk workspace, as a whole domain under ``woof run`` does."""
    from woof.core.streaming import prime_lazy_carriers
    from tilestream import driver, harness, physics_inventory

    from tilestream.test_gate import hold_the_run_doors_workspace

    cfg = harness.make_config(
        NX, NY, NZ, **{**dict(moist=True, mp_physics=mp_physics, ztop=20000.0,
                              km_opt=4, sf_sfclay_physics=91), **options})
    state, _ = physics_inventory.default_builder(cfg, 7)
    held = hold_the_run_doors_workspace(state, cfg)
    assert held is (getattr(cfg, "ra_rrtmg_variant", None) == "rte-rrtmgp"
                    and cfg.ra_lw_physics == 4)
    prime_lazy_carriers(state, cfg)
    start = {key: cp.asnumpy(value) for key, value
             in physics_inventory.carrier_inventory(state).items()}
    scalars = physics_inventory.carrier_scalars(state)
    harness.run_steps(state, cfg, nsteps)
    want = {key: cp.asnumpy(value) for key, value
            in physics_inventory.carrier_inventory(state).items()}
    want_scalars = physics_inventory.carrier_scalars(state)
    del state

    # Slots the schemes allocate on first use start at zero; the store has
    # to hold them before the first sweep.
    for key, value in want.items():
        start.setdefault(key, np.zeros_like(value))
    store = {key: cp.asarray(value) for key, value in start.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        driver.run_tiled(
            store, cfg, *tile, halo=harness.halo_radius(cfg), nsteps=nsteps,
            nbuffers=nbuffers, inventory_fn=physics_inventory.carrier_inventory,
            nz=NZ, tile_state_factory=driver.make_physics_tile_state,
            scalars=scalars)
    cp.cuda.runtime.deviceSynchronize()
    got = physics_inventory.carrier_inventory(store)
    differ = [key for key in sorted(want)
              if want[key].tobytes() != cp.asnumpy(got[key]).tobytes()]
    return differ, want_scalars, scalars


@pytest.mark.parametrize("nbuffers", (1, 2))
@pytest.mark.parametrize("mp_physics", (50, 51, 52, 53))
def test_a_tiled_p3_run_is_the_resident_run_from_its_first_step(mp_physics, nbuffers):
    differ, want, got = tiled_against_resident(mp_physics, nbuffers=nbuffers)
    assert differ == []
    assert got["p3_itimestep"] == want["p3_itimestep"] == 2


@pytest.mark.parametrize("variant", ("rte-rrtmgp", "rrtmg_legacy"))
@pytest.mark.parametrize("surface", (dict(sf_surface_physics=3, num_soil_layers=9),
                                     dict(sf_surface_physics=2, num_soil_layers=4)), ids=("ruc", "noah"))
@pytest.mark.parametrize("pbl", (dict(sf_sfclay_physics=5, bl_pbl_physics=5),
                                 dict(sf_sfclay_physics=91, bl_pbl_physics=1)), ids=("mynn", "ysu"))
def test_a_tiled_ruc_or_mynn_run_is_the_resident_run_from_its_first_step(pbl, surface, variant):
    """With RTE-RRTMGP the resident run solved longwave in the workspace
    branch and every tile in the other, a last bit apart: on a 3 km Great
    Lakes case 87 of 191 history variables differed after one minute."""
    differ, _, _ = tiled_against_resident(
        8, nsteps=3, nbuffers=2, ra_lw_physics=4, ra_sw_physics=4, radt_minutes=0.05,
        ra_rrtmg_variant=variant, bldt=0.0, **pbl, **surface)
    assert differ == []


@pytest.mark.parametrize("mp_physics", (50, 53))
def test_the_fused_p3_arm_starts_every_tile_from_the_domain_count(mp_physics):
    """``p3_backend = "fused"`` composes the same kernels in three launches
    and keeps the same count; it is carried the same way."""
    differ, want, got = tiled_against_resident(mp_physics, nbuffers=2, p3_backend="fused")
    assert differ == []
    assert got["p3_itimestep"] == want["p3_itimestep"] == 2


@pytest.mark.parametrize("mp_physics", (50, 51, 52, 53))
def test_a_streamed_analysis_frame_diagnoses_every_p3_scheme(mp_physics):
    """The first history frame of a ``[tiles]`` run diagnoses reflectivity on
    64-row slabs staged from the host store (woof/core/refl.py
    ANALYSIS_SLAB_FIELDS).  A two-category slab had no ``qir2`` or ``qib2``
    and every tiled ``mp_physics = 52`` run stopped there.  The slab frame is
    the resident frame, word for word."""
    from woof.core import refl
    from woof.core.p3_tables import P3_TRANSPORT_FIELDS
    from tilestream import harness, physics_inventory

    cfg = harness.make_config(
        NX, NY, NZ, moist=True, mp_physics=mp_physics, ztop=20000.0,
        km_opt=4, sf_sfclay_physics=91)
    state, _ = physics_inventory.default_builder(cfg, 7)
    rng = np.random.default_rng(mp_physics)
    for name in P3_TRANSPORT_FIELDS[mp_physics] + ("qc", "qr"):
        field = getattr(state, name)
        field[...] = cp.asarray(rng.uniform(0.0, 1e-3 if name.startswith("q") else 1e5,
                                            field.shape).astype(field.dtype))
    slabs = refl.analysis_refl_10cm(state, array_module=np)
    resident = cp.asnumpy(refl.analysis_refl_10cm(state))
    assert slabs.tobytes() == resident.tobytes()
    # A scheme field the slab list lacks fails above only when the diagnostic
    # reads it; the list has to hold every field the scheme transports.
    assert set(P3_TRANSPORT_FIELDS[mp_physics]) <= set(refl.ANALYSIS_SLAB_FIELDS)
