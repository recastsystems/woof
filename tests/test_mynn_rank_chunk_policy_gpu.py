"""Fixed per-rank MYNN widths preserve the resident forecast's exact words."""
from dataclasses import replace
import gc

import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


@pytest.fixture(autouse=True)
def _release_forecast_cycles():
    import cupy as cp

    # Resident/template physics point back to their DomainState. Uncollected
    # cases retain 1.3-1.6 GB each, independent of the rank-width policy.
    def release():
        cp.cuda.Device().synchronize()
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    release()
    yield
    release()


@pytest.mark.parametrize("widths", [(8192, 8192), (32768, 32768), (8192, 32768)])
def test_rank_widths_match_resident_carriers_for_six_steps(widths):
    import cupy as cp

    from woof.core import dycore, streaming
    from woof.core.devices import DeviceOptions
    from woof.core.mynn_pbl_scratch import (
        SLOT_GSD41_DIAGNOSTICS, SLOT_ZERO_FACE, mynn_pbl_borrowed_bytes,
        mynn_pbl_scratch_shapes)
    from woof.core.transient_block import ALIGN, mynn_borrows
    from tilestream.ranks_gate import config, fixture

    cfg = replace(config(256, 192, 12, rung="mynn"),
                  mp_physics=6, ra_physics=0, sf_surface_physics=0,
                  num_soil_layers=4)
    resident, bundle = fixture(cfg)
    options = DeviceOptions(count=2, ids=(0, 0))
    run = streaming.ranked_domain_builder(
        bundle, clock=None, options=options, mynn_column_chunks=widths)(
            None, cfg, streaming.ranked_decision(cfg, options)).tiled_run
    inventory = streaming.streamed_store_inventory()
    try:
        for _ in range(6):
            dycore.step(resident, cfg)
            run.sweep(1)
            actual = run.store
            for name, array in inventory(resident).items():
                assert actual[name].tobytes() == cp.asnumpy(array).tobytes(), name
        for rank, tile in enumerate(run.tiles):
            width = min(widths[rank], run.sub_cfgs[rank].nx * run.sub_cfgs[rank].ny)
            assert tile._mynn_rank_column_chunk == width
            assert run.devices_report()["mynn_column_chunks"][rank] == width
            version = cfg.bl_mynn_version
            shapes = mynn_pbl_scratch_shapes(width, cfg.nz, bl_mynn_version=version)
            persistent = shapes
            if mynn_borrows(tile, version):
                # A rank with no shared arena borrows MYNN's write-before-read
                # slots from its transient block for each call
                # (MynnPblScratch.from_state), so they are not held in
                # _scratch between steps: the block's high-water mark is
                # the borrowed layout of this width.  The constant-zero
                # feeds all view the one zero face slot.
                _, held = mynn_pbl_borrowed_bytes(width, cfg.nz, bl_mynn_version=version)
                block = tile.transient_block()
                assert held - ALIGN < block.high_water <= held <= block.capacity
                assert block.overflow_bytes == 0
                persistent = {slot: shapes[slot] for slot in
                              (SLOT_ZERO_FACE, SLOT_GSD41_DIAGNOSTICS) if slot in shapes}
            for slot, shape in persistent.items():
                assert tile._scratch[slot].shape == shape, slot
    finally:
        run.close()
