"""QNSE's updraft history does not depend on how the grid is cut.

WRF's MFSHCONV carries every updraft of a tile up to the tile's highest one, so RV_UP above a column's own updraft
was another number on every tiling: 9,600 of 244,992 values of a 96 x 88 x 29 domain, by up to 2.3 g/kg, between one
card and 24 x 32 tiles (21 Dec 2026).  Strict numerics keeps WRF's rule.
"""
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


@pytest.mark.gpu
def test_a_qnse_step_on_tiles_writes_the_words_of_one_card(monkeypatch):
    from woof.core import streaming
    from woof.core.dycore import step
    from woof import numerics
    from tilestream import physics_inventory, test_join as join
    monkeypatch.setattr(numerics, "strict_promised", lambda: False)
    cfg = join.join_cfg(nx=96, ny=88, nz=29, rung="+YSU PBL", dt=3.0, run_seconds=180.0,
                        bl_pbl_physics=4, sf_sfclay_physics=4)
    first, _ = join.build_domain(cfg, warmup=0)
    last, _ = join.build_domain(cfg, seed=join.SEED + 1, warmup=0)
    edges = join.domain_boundaries(cfg, first, last, seconds=3600.0)
    states = []
    for _ in range(2):
        state, _ = join.build_domain(cfg, boundaries=edges, warmup=0)
        for _ in range(40):
            step(state, cfg, refl_10cm_due=False)
        states.append(state)
    whole, cut = states
    options = streaming.StreamingOptions(mode="on", tile_nx=24, tile_ny=32, nbuffers=1, store="host",
                                         max_redundancy=False)
    node = SimpleNamespace(parent=None, cfg=SimpleNamespace(grid_id=1))
    tiles = streaming.make_stepper(cut, cfg, options, build=streaming.prepared_domain_builder(node))
    resident = streaming.make_stepper(whole, cfg, streaming.OFF)
    resident(whole, cfg, refl_10cm_due=False)
    tiles(cut, cfg, refl_10cm_due=False)
    cp.cuda.get_current_stream().synchronize()
    expected = physics_inventory.carrier_inventory(whole)
    assert "fields/rv_up" in expected and float(cp.abs(whole.physics.fields["rc_up"]).max()) >= 0.0
    assert [name for name, value in expected.items()
            if cp.asnumpy(value).tobytes() != np.asarray(tiles.store[name]).tobytes()] == []
