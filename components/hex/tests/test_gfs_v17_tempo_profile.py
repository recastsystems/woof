"""Suite gfs_v17's microphysics: TEMPO as GFS v17 runs it (engine RunConfig tempo_profile = "gfs_v17").

The engine proves the column word for word against ccpp-physics mp_tempo (woof tools/tempo_ref/gfs); here the
door's part: the suite names the profile, the scalars it transports are TEMPO's GFS eight (plus the boundary
layer's TKE), and the door hands the engine no sedimentation word and refuses one by name.
"""
import pytest

# Resolving this suite plans its scalar block from the engine's column seam, whose module imports CuPy: on a
# machine without CuPy the selection is refused by name (woof.hex.physics_suites), so these run where CuPy is
# installed (tier 3; no device is needed).
pytestmark = pytest.mark.gpu

from woof.hex.global_door import GlobalDoorError, microphysics_inner_step
from woof.hex.physics_suites import resolve_physics


def _gfs():
    return resolve_physics("gfs_v17", mesh="x1.163842")


def test_suite_names_the_profile_and_the_gfs_scalar_set():
    r = _gfs()
    assert r.settings["tempo_profile"] == "gfs_v17"
    assert r.settings["tempo_version"] == "v3.2.5"
    species = set(dict(r.column_profile)["species"])
    assert {"qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr"} <= species
    assert not species & {"nc", "nwfa", "nifa", "ng", "volg"}


@pytest.mark.parametrize("dt, given, calls, seconds", [
    (360.0, None, 1, 360.0),    # dt_inner = the model step: one call (GFS workflow with sedi_semi)
    (720.0, None, 1, 720.0),
    (360.0, 300.0, 1, 360.0),   # NOAA's 60 km case: nint(1.2) = 1
    (720.0, 300.0, 2, 360.0),
    (150.0, 300.0, 1, 300.0),   # the driver's raise to dt_inner
])
def test_door_takes_the_gfs_driver_rule_and_passes_nothing(dt, given, calls, seconds):
    r = _gfs()
    overrides = {} if given is None else {"tempo_inner_seconds": given}
    step = microphysics_inner_step(dt, r.selectors, overrides, settings=r.settings)
    assert (step["calls_per_step"], step["call_seconds"]) == (calls, seconds)
    assert step["pass_words"] == {} and not step["pass_to_engine"]


@pytest.mark.parametrize("word", ["tempo_sedi_semi", "tempo_decfl"])
def test_door_refuses_a_sedimentation_word_under_the_profile(word):
    r = _gfs()
    with pytest.raises(GlobalDoorError, match="tempo_profile=gfs_v17"):
        microphysics_inner_step(360.0, r.selectors, {word: 1}, settings=r.settings)
