"""The reflectivity route's post-step hook keeps WRF's dry history T.

``tilestream.driver.reflectivity_run_kwargs`` installs the post-step hook of
the tilestream lanes' sweeps (``streaming.refl_handoff_hook``).  Under strict
numerics the hook copies each tile's solve-end ``T`` into
``scratch/wrf_history_t``, which the frame writes as ``T``.  Built without
``dry_history_temperature`` it copied the moist potential temperature under
``use_theta_m = 1``, so the frame's ``T`` was not the dry ``T`` the resident
and ranked roads write.  (``streaming.attach``'s hook is held on a card by
tests/test_tiled_device_store_gpu.py.)
"""
import contextlib

import numpy as np


class _Tile:
    physics = None
    chem = None

    def __init__(self, use_theta_m):
        self.use_theta_m = use_theta_m
        self.thp = np.full((2, 3, 4), 7.5, np.float32)
        self.slot = np.zeros((2, 3, 4), np.float32)

    def existing_scratch(self, name):
        return self.slot if name == "wrf_history_t" else None

    def total_theta(self):
        return np.full((2, 3, 4), 302.25, np.float32)


def _hook():
    from tilestream import driver
    from tilestream import physics_inventory as physinv
    out = driver.reflectivity_run_kwargs(
        {"tile_state_factory": lambda tile_cfg: None}, {physinv.REFL_KEY: np.zeros(1)})
    return out["post_step_hook"]


def test_the_reflectivity_route_keeps_the_dry_history_t_under_theta_m():
    tile = _Tile(use_theta_m=1)
    _hook()(tile, None, 0, contextlib.nullcontext())
    assert np.all(tile.slot == np.float32(2.25))


def test_the_reflectivity_route_keeps_theta_under_dry_theta():
    tile = _Tile(use_theta_m=0)
    _hook()(tile, None, 0, contextlib.nullcontext())
    assert np.all(tile.slot == np.float32(7.5))
