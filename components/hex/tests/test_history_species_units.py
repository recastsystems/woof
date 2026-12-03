"""A history frame labels every species of the run's own row: units and a long name, from the species registry.

THE BREAKAGE THIS PREVENTS (15 km, 127 levels, tempo_edmf on 16 cards, 26 Nov 2026): the frame writer labelled from
its six-species WSM6 default, so seven TEMPO species (nc, ng, ni, nifa, nr, nwfa, volg) were written with empty units
and no long name; renderers and product readers read those attributes.
"""
import inspect

import pytest

from woof.hex import species_row
from woof.hex.drivers import run_cuda_v841_full_physics_x4 as x4


def _rows():
    rows = {**species_row.declared_species_rows(), **species_row.registered_species_rows(),
            **species_row.registered_engine_rows()}
    return sorted(rows.items())


@pytest.mark.parametrize("name,row", _rows(), ids=[name for name, _ in _rows()])
def test_every_registered_species_has_units_and_a_long_name(name, row):
    attributes = x4.species_attributes(row.names())
    assert set(attributes) == set(row.names())
    for species, (units, long_name) in attributes.items():
        assert units.strip(), (name, species)
        assert long_name.strip(), (name, species)


def test_the_writer_reads_the_runs_row_from_the_snapshot():
    tempo_like = next((row for _, row in _rows() if len(row.names()) > len(x4.SCALAR_NAMES)), None)
    if tempo_like is None:
        pytest.skip("no registered row with more species than WSM6 in this environment")
    names = tuple(tempo_like.names())
    assert x4.snapshot_scalar_names({"arrays": {}, "scalar_names": list(names)}) == names
    assert x4.snapshot_scalar_names({"arrays": {}}) == tuple(x4.SCALAR_NAMES)   # the frozen harness's own row
    extra = [species for species in names if species not in x4.SCALAR_NAMES]
    attributes = x4.species_attributes(names)
    assert all(attributes[species][0] and attributes[species][1] for species in extra)


def test_every_route_hands_the_row_to_the_writer():
    from woof.hex.drivers import fullstep_lts_forecast_v841, run_cuda_v841_forecast, samehost_forecast_v841
    assert '"scalar_names": tuple(scalar_names)' in inspect.getsource(x4.capture_snapshot)
    assert '"scalar_names": tuple(host["scalar_names"])' in inspect.getsource(samehost_forecast_v841)
    assert '"scalar_names": tuple(host["scalar_names"])' in inspect.getsource(fullstep_lts_forecast_v841)
    assert '"scalar_names": snapshot["scalar_names"]' in inspect.getsource(run_cuda_v841_forecast)
    writer = inspect.getsource(x4.write_snapshot_netcdf)
    assert "snapshot_scalar_names(snapshot)" in writer and '"long_name"' in writer


def test_a_block_no_row_declares_whole_is_labelled_without_stopping():
    """tempo_edmf's block with no engine row registered resolves to the mp_wsm6 prefix; its other species are labelled
    from whichever row declares them, and none raises (the forecast stopped at its first frame before)."""
    from woof.hex.drivers.run_cuda_v841_full_physics_x4 import species_attributes
    from woof.hex.species_row import species_row_for_names
    names = ("qv", "qc", "qr", "qi", "qs", "qg", "nc", "ni", "nr", "zz_not_a_species")
    assert species_row_for_names(names).scheme_name == "mp_wsm6"
    got = species_attributes(names)
    assert set(got) == set(names)
    assert got["qv"][0] and got["zz_not_a_species"] == ("", "")
    assert all(isinstance(u, str) and isinstance(d, str) for u, d in got.values())


def test_the_frame_names_the_scheme_the_run_registered_not_the_writers_prefix_row():
    """A writer with no engine row reads tempo_edmf's block as its mp_wsm6 prefix; the snapshot carries the scheme the
    run registered, and the frame's refl10cm_provenance names it."""
    import inspect
    from woof.hex.drivers import fullstep_lts_forecast_v841, run_cuda_v841_forecast, samehost_forecast_v841
    names = ("qv", "qc", "qr", "qi", "qs", "qg", "nc", "ni", "nr")
    assert x4.snapshot_species_scheme({"arrays": {}}, names)[1] == "mp_wsm6"          # the prefix, with no carried scheme
    assert x4.snapshot_species_scheme({"arrays": {}, "species_scheme": ("tempo", "mp_tempo")}, names) == ("tempo",
                                                                                                         "mp_tempo")
    writer = inspect.getsource(x4.write_snapshot_netcdf)
    assert "snapshot_species_scheme(snapshot, names)" in writer and "species_row_for_names(names)" not in writer
    assert '"species_scheme": species_scheme_of(scalar_names)' in inspect.getsource(x4.capture_snapshot)
    assert '"species_scheme": proof.species_scheme_of(host["scalar_names"])' in inspect.getsource(samehost_forecast_v841)
    assert inspect.getsource(fullstep_lts_forecast_v841).count('"species_scheme": proof.species_scheme_of(') == 2
    assert '"species_scheme": snapshot["species_scheme"]' in inspect.getsource(run_cuda_v841_forecast)
