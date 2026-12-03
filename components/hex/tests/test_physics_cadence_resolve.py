"""A selection the engine refuses at the seam's own PBL cadence is refused when it resolves, not at host preparation."""
import importlib

import pytest

from woof.hex import engine_registry
from woof.hex.physics_suites import PhysicsSelectionRefusal, resolve_physics


def _generic_seam_or_skip():
    problem = engine_registry.generic_seam_problem(None)
    if problem is not None:
        pytest.skip(f"no generic column seam in the installed engine: {problem}")
    # The seam's source can be present while the seam cannot be imported: its plan imports the GPU array module,
    # and the public CPU battery installs none, so resolution stops at "could not be imported" before any cadence
    # is judged.  THE BREAKAGE: all five tests here failed on the public CI CPU job.  Only a missing CuPy skips;
    # any other import failure of the seam is a defect and fails.
    try:
        importlib.import_module(engine_registry.GENERIC_SEAM_MODULE)
    except ImportError as error:
        if (error.name or "").split(".")[0] not in {"cupy", "cupyx"}:
            raise
        pytest.skip(f"the engine's column seam needs CuPy, which this process lacks: {error}")


def test_a_boundary_layer_refused_at_every_positive_cadence_is_refused_at_resolve():
    # gpuwm 3.0.6 refuses SA-TKE-EDMF (bl_pbl_physics=901) at any positive bldt, and the column
    # seam always runs a positive one: before this, the selection resolved and the forecast door
    # stopped seconds later at host preparation with a traceback, exit 2.
    _generic_seam_or_skip()
    from woof.config import RunConfig, validate_run_config
    try:
        validate_run_config(RunConfig(nx=4, ny=4, nz=10, dx=12000.0, dy=12000.0, dt=60.0, ztop=20000.0,
                                      run_seconds=0.0, moist=True, bl_pbl_physics=901, sf_sfclay_physics=1,
                                      bldt=1.0))
    except ValueError:
        pass
    else:
        pytest.skip("this engine admits SA-TKE-EDMF at a positive cadence; nothing to refuse")
    with pytest.raises(PhysicsSelectionRefusal, match="bldt"):
        resolve_physics("arwen_mpas_column", {"config_pbl_scheme": "ccpp-tke-edmf"}, mesh="x1.40962")


@pytest.mark.parametrize("over", [
    {"config_microp_scheme": "mp_tempo"},
    {"config_lsm_scheme": "sf_noah"},
    {"config_convection_scheme": "cu_kain_fritsch"},
    {"mp_physics": "10", "config_convection_scheme": "cu_grell_freitas", "config_lsm_scheme": "sf_noah",
     "config_radt_lw_scheme": "rrtmgp_lw", "config_radt_sw_scheme": "rrtmgp_sw"},
])
def test_selections_the_seam_runs_still_resolve(over):
    _generic_seam_or_skip()
    result = resolve_physics("arwen_mpas_column", over, mesh="x1.40962")
    assert result.seam == "engine"
