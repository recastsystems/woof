"""The EEPS suite is priced by its grid, not at the widest frame ever recorded."""
from datetime import datetime

from woof.config import RunConfig
from woof.core import preflight
from woof.experiment import experiment_from_run_config


def _eeps(n):
    cfg = RunConfig(nx=n, ny=n, nz=49, dx=3000, dy=3000, ztop=15000, dt=15, run_seconds=60, moist=True,
                    mp_physics=6, bl_pbl_physics=16, sf_sfclay_physics=1, sf_surface_physics=2)
    return experiment_from_run_config(cfg, datetime(2026, 5, 26, 12))


def test_eeps_is_priced_at_its_own_frame():
    exp = _eeps(100)
    assert "eeps" in preflight.physics_kernel_modules(exp)
    assert "eeps" not in preflight.assumed_bound_modules(preflight.physics_kernel_modules(exp))
    assert preflight.kernel_local_frame_bytes(exp)["eeps"] == 0
    assert max(preflight.kernel_local_frame_bytes(exp).values()) < preflight.assumed_bound_modules.__globals__[
        "_kernel_frame_recordings"].assumed_frame_bound()


def test_a_unit_read_through_its_own_loader_is_priced_at_that_reading():
    """The breakage: Eta Ferrier (mp_physics = 95) sat in both tables, was priced at the widest frame ever recorded,
    and a 90 x 90 forecast was refused for 13.23 GiB on a 5,000 MiB budget it runs in."""
    for unit, row in preflight.CHAINED_TRANSLATION_UNIT_FRAMES.items():
        assert unit not in preflight.assumed_bound_modules({unit})
    cfg = RunConfig(nx=90, ny=90, nz=49, dx=3000, dy=3000, ztop=15000, dt=15, run_seconds=60, moist=True,
                    mp_physics=95, bl_pbl_physics=1, sf_sfclay_physics=1, sf_surface_physics=2)
    exp = experiment_from_run_config(cfg, datetime(2026, 5, 26, 12))
    assert preflight.kernel_local_frame_bytes(exp)["etanew"] == 0
