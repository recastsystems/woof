"""A strict [tiles] or split run resumed from its checkpoint reads the carried mass.

THE BREAKAGE (3.0.12 candidate, plain 3 km HRRR-route case, strict numerics):
a one-card ``[tiles]`` run resumed from its own 14 UTC checkpoint wrote another
15 UTC frame than the uninterrupted run, 209 of 313 checkpoint arrays apart,
while the resident run's strict resume was exact.  A streamed store is primed
with the strict mass carriers marked cold (``_wrf_mass_carriers_cold``: allocated,
not yet produced).  The resident reader restores the marker from the header,
absent meaning warm; the streamed reader set it only when the header named it,
and the streamed writer never named it, so the resumed run kept its fresh
store's cold marker and its first step re-diagnosed the carried mass
(``state_serialization_contract.carried_wrf_muts`` returns ``None`` when cold)
instead of reading the restored one.
"""
from types import SimpleNamespace

from tilestream.checkpoint import restart_scalars, strict_mass_header
from tilestream.physics_inventory import set_carrier_scalars

MUTS = "scratch/wrf_exact_muts"


def _header(manifest, scalars):
    header = {"elapsed_seconds": 36.0,
              "array_manifest": {name: {"shape": [80, 96], "dtype": "float32"}
                                 for name in manifest}}
    header.update(strict_mass_header(header["array_manifest"], scalars))
    return header


def _fresh_tile():
    """A tile buffer of a resumed run: primed cold, as streaming primes it."""
    held = object()
    return SimpleNamespace(elapsed_seconds=0.0, _wrf_mass_carriers_cold=True,
                           _wrf_mass_carriers_ready=False,
                           existing_scratch=lambda slot: held if slot == "wrf_exact_muts" else None), held


def test_a_stepped_strict_checkpoint_resumes_with_its_carried_mass():
    from woof.state_serialization_contract import carried_wrf_muts

    written = {"elapsed_seconds": 36.0, "wrf_mass_carriers_cold": False,
               "wrf_mass_carriers_ready": True}
    header = _header({MUTS, "state/mup"}, written)
    assert "wrf_mass_carriers_cold" not in header, "a warm checkpoint carries no marker"
    restored = restart_scalars(header)
    assert restored["wrf_mass_carriers_cold"] is False
    # The resumed run's clock dict still holds its fresh store's priming;
    # the restore replaces it (StreamedRestart.apply: scalars.update).
    clock = {"elapsed_seconds": 0.0, "wrf_mass_carriers_cold": True}
    clock.update(restored)
    tile, held = _fresh_tile()
    set_carrier_scalars(tile, clock)
    assert tile._wrf_mass_carriers_cold is False
    assert carried_wrf_muts(tile) is held


def test_a_cold_strict_checkpoint_resumes_cold():
    written = {"elapsed_seconds": 0.0, "wrf_mass_carriers_cold": True,
               "wrf_mass_carriers_ready": False}
    header = _header({MUTS, "state/mup"}, written)
    assert header["wrf_mass_carriers_cold"] is True
    assert header["strict_mass_carriers"] == {"ready": False, "start_diagnostics_carried": False}
    assert restart_scalars(header)["wrf_mass_carriers_cold"] is True


def test_a_default_numerics_checkpoint_is_untouched():
    header = _header({"state/mup"}, {"elapsed_seconds": 36.0})
    assert "strict_mass_carriers" not in header and "wrf_mass_carriers_cold" not in header
    restored = restart_scalars(header)
    assert "wrf_mass_carriers_cold" not in restored
    assert "wrf_mass_carriers_ready" not in restored
