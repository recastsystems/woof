"""A Noah-MP [tiles] run binds tile buffers that compacted another footprint.

BREAKAGE PREVENTED.  Noah-MP's compacted land list (29064b5ddc, 3.0.12) is a
flattened-column cache built on the first call after a buffer exists.  A tile
buffer built with a warm-up step compacted its own neutral surface, and the
[tiles] road marked rotating buffers only after its geography walk, which then
refused every Noah-MP row of ``python -m tilestream.test_gate`` with
GeographyNotGatherable on ``_compact_surface_layout``; a buffer serving one
tile kept the stale list.  Each buffer now drops the list before the walk
(tilestream/driver.py, noahmp_surface_device.forget_compact_layout), and both
rows below must write the monolithic run's carriers word for word.
"""
import pytest

from conftest import requires_gpu


@requires_gpu
@pytest.mark.parametrize("nbuffers", [
    3,    # 2x2 tiles on 3 buffers: handed between footprints, full-grid layout
    4,    # one buffer per tile: compacted again from the gathered surface
])
def test_noahmp_tiles_on_a_real_projection_is_the_monolithic_run(nbuffers):
    from tilestream import test_gate as gate

    record = gate.geography_case("full+MYNN+Noah-MP", tile_nx=48, tile_ny=40,
                                 nsteps=3, nbuffers=nbuffers)
    assert record["tiles"] == 4
    assert record["bitexact"], record["differing"][:8]
    assert record["scalars_ok"] and record["geo_readonly"]


@requires_gpu
def test_the_geography_walk_passes_a_parents_compacted_land_list():
    """tilestream.test_gate's 'geography gathered' precondition walks a resident
    Noah-MP parent that stepped once: on its all-land domain the compacted land
    list is as long as the column count, and the walk refused it as geography.
    The list is checked against its carriers on every read, so the walk passes it."""
    from woof.core import noahmp_surface_device as device
    from tilestream import driver, harness
    from tilestream import test_gate as gate

    nx, ny = 64, 48
    cfg = gate.geography_cfg("full+MYNN+Noah-MP", nx, ny)
    parent, pdrv = harness.make_physics_state(cfg, gate.SEED,
                                              geography=harness.make_geography(cfg))
    harness.run_steps(parent, cfg, 1)
    params = pdrv.noahmp_params
    assert device._COMPACT_CACHE in type(params).carrier_checked_caches
    held = params.__dict__[device._COMPACT_CACHE][2]
    assert int(held["land_j"].size) == nx * ny
    driver.assert_geography_gathered(parent)
