"""KIAPS SAS and GRIMS on a split or streamed grid.

Both made arrays at their first call (the SAS callable's ``raincv``; ``shcu_wstar`` and ``shcu_delta`` of the PBL that
GRIMS reads), after a split or streamed run had planned its fields, so ``cu_physics = 14`` and ``shcu_physics = 3``
stopped in the first step on tiles and on two cards ("inventory changed identity mid-run", 22 Dec 2026).
"""
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


@pytest.mark.gpu
@pytest.mark.parametrize("scheme", [dict(cu_physics=14, cudt_minutes=0.0), dict(shcu_physics=3)],
                         ids=["ksas", "grims"])
def test_the_field_set_is_whole_before_the_first_step_and_tiles_equal_one_card(scheme):
    from woof.core import streaming
    from woof.core.dycore import step
    from tilestream import physics_inventory, test_join as join
    cfg = join.join_cfg(nx=96, ny=88, nz=29, rung="+YSU PBL", dt=3.0, run_seconds=180.0, **scheme)
    first, _ = join.build_domain(cfg, warmup=0)
    last, _ = join.build_domain(cfg, seed=join.SEED + 1, warmup=0)
    edges = join.domain_boundaries(cfg, first, last, seconds=3600.0)
    whole, _ = join.build_domain(cfg, boundaries=edges, warmup=0)
    cut, _ = join.build_domain(cfg, boundaries=edges, warmup=0)
    for state in (whole, cut):
        for _ in range(20):
            step(state, cfg, refl_10cm_due=False)
    fresh, _ = join.build_domain(cfg, boundaries=edges, warmup=0)
    late = {name for name in set(physics_inventory.carrier_inventory(whole))
            - set(physics_inventory.carrier_inventory(fresh))
            if name.startswith(("fields/", "cumulus/"))}
    assert late == set()
    options = streaming.StreamingOptions(mode="on", tile_nx=24, tile_ny=32, nbuffers=1, store="host",
                                         max_redundancy=False)
    node = SimpleNamespace(parent=None, cfg=SimpleNamespace(grid_id=1))
    tiles = streaming.make_stepper(cut, cfg, options, build=streaming.prepared_domain_builder(node))
    resident = streaming.make_stepper(whole, cfg, streaming.OFF)
    for _ in range(3):
        resident(whole, cfg, refl_10cm_due=False)
        tiles(cut, cfg, refl_10cm_due=False)
    cp.cuda.get_current_stream().synchronize()
    expected = physics_inventory.carrier_inventory(whole)
    assert [name for name, value in expected.items()
            if cp.asnumpy(value).tobytes() != np.asarray(tiles.store[name]).tobytes()] == []
