"""The slab scheme's soil layers reach a split or streamed run's history.

The five-layer slab scheme published ZS and DZS a second time from its driver.
No tile store holds that pair, so every split or streamed run of
``morrison-mp10-ysu-mm5-slab-kf-rte-rrtmgp-v1`` stopped at its first history
frame.  The run's fixed words carry the same pair, as for every land scheme.
"""
import numpy as np

from woof.config import RunConfig

GRID = dict(nx=150, ny=150, nz=49, dx=3000.0, dy=3000.0, ztop=16000.0, dt=12.0,
            run_seconds=60.0)


def test_slab_soil_layers_are_the_runs_fixed_words():
    from woof.core.slab import SlabParameters
    from woof.io.history_layout import live_state_history_fields, run_static_history_fields
    import inspect
    cfg = RunConfig(**GRID, sf_surface_physics=1, num_soil_layers=5)
    words = run_static_history_fields(cfg)
    own = SlabParameters.from_config(cfg)
    assert words["ZS"].tobytes() == np.asarray(own.zs, np.float32).tobytes()
    assert words["DZS"].tobytes() == np.asarray(own.dzs, np.float32).tobytes()
    assert '"ZS"]' not in inspect.getsource(live_state_history_fields)
