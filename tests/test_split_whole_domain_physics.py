"""What a cut domain refuses by name.

SASE (bl_pbl_physics = 900) solves its closure constants from means over the
whole domain and Price-Rind lightning counts the domain's storm cells: a
rank or a tile would take both over its own window.  Until now such a run
went through its setup and then stopped on a line that named neither (a
history row the frame plan could not publish, an array of shape (6,)).  The
ready-made SSiB and Grell-Devenyi suites stopped the same way, on a status word
of shape (1,) and an averaging clock of shape (4,).
"""
from types import SimpleNamespace

import pytest

from woof.config import SASE_PBL_SCHEME, RunConfig
from woof.core.devices import DevicesRefused, validate_ranked_physics
from woof.core.streaming import StreamingRefused, attach

GRID = dict(nx=150, ny=150, nz=49, dx=3000.0, dy=3000.0, ztop=16000.0, dt=12.0,
            run_seconds=60.0)


@pytest.mark.parametrize("option, says", [
    (dict(bl_pbl_physics=SASE_PBL_SCHEME), "means over the whole domain"),
    (dict(lightning_option=1), "storm cells"),
    (dict(lightning_option=2), "storm cells"),
    (dict(lightning_option=11), "activation clock"),
    (dict(sf_surface_physics=8), "SSiB"),
    (dict(cu_physics=93, cu_rad_feedback=True, cu_diag=0), "averaging clock"),
    (dict(cu_physics=5, cu_rad_feedback=False, cu_diag=1), "averaging clock"),
])
def test_whole_domain_physics_is_refused_by_name_on_a_cut(option, says):
    cfg = SimpleNamespace(**{**GRID, "ensdim": 144, "grid_id": 1, "chem_sets": "", **option})
    with pytest.raises(DevicesRefused, match=says):
        validate_ranked_physics(cfg)
    with pytest.raises(StreamingRefused, match=says):
        attach(None, cfg, SimpleNamespace(stream=True), tile_state_factory=None)


def test_other_schemes_still_run_cut():
    validate_ranked_physics(RunConfig(**GRID, bl_pbl_physics=1))
    validate_ranked_physics(RunConfig(**GRID, cu_physics=3))
