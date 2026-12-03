"""History frames label an engine option's prognostic scalar from the engine registry (tempo_edmf's tke_edmf).

THE BREAKAGE THIS PREVENTS (hex 0.7.0, 60 km tempo_edmf frames on an RTX 5090, 27 Nov 2026): tke_edmf is no microphysics
species, so every frame wrote it with empty units."""
import pytest

from woof.hex import engine_registry
from woof.hex.drivers import run_cuda_v841_full_physics_x4 as x4

REGISTRY = {"components": {"pbl": {"options": {"ccpp-tke-edmf": {"extensions": {"prognostic_scalars": {
    "tke_edmf": {"units": "m2 s-2", "initial_value": 0.2}}}}, "ysu": {}}}, "mp": {"options": {"x": None}}}}



def test_the_registry_reader_names_each_declared_scalar(monkeypatch):
    monkeypatch.setattr(engine_registry, "load_registry", lambda checkout=None: REGISTRY)
    assert engine_registry.prognostic_scalars() == {
        "tke_edmf": ("m2 s-2", "prognostic scalar of the pbl option ccpp-tke-edmf")}


def test_a_frame_labels_tke_edmf_and_keeps_an_undeclared_name_empty(monkeypatch):
    monkeypatch.setattr(engine_registry, "load_registry", lambda checkout=None: REGISTRY)
    labels = x4.species_attributes(["qv", "tke_edmf", "not_declared_anywhere"])
    assert labels["tke_edmf"] == ("m2 s-2", "prognostic scalar of the pbl option ccpp-tke-edmf")
    assert labels["not_declared_anywhere"] == ("", "")
    assert labels["qv"][0]


def test_the_installed_engine_declares_tke_edmf():
    try:
        scalars = engine_registry.prognostic_scalars()
    except Exception as error:
        pytest.skip(f"no engine registry here: {error}")
    assert scalars.get("tke_edmf", ("",))[0] == "m2 s-2"


def test_an_engine_derived_row_never_relabels_a_declared_species_or_tke_edmf(monkeypatch):
    from woof.hex import species_row

    monkeypatch.setattr(engine_registry, "load_registry", lambda checkout=None: REGISTRY)
    derived = species_row.engine_species_row(
        scheme_name="mp_tempo@900", mp_physics=28,
        species=("qv", "qc", "qr", "qi", "qs", "qg", "nc", "ni", "nr", "tke_edmf"),
        mass_species=("qv", "qc", "qr", "qi", "qs", "qg"))
    # The derived row is the one engine row of this process: every registry view sees the same row (a row another
    # test registered is not this test's).
    monkeypatch.setattr(species_row, "_ENGINE_ROWS", {"mp_tempo@900": derived})
    monkeypatch.setattr(species_row, "species_row_for_names", lambda names: derived)
    labels = x4.species_attributes(["qc", "nc", "tke_edmf"])
    assert labels["qc"][1] == "cloud water mixing ratio"
    assert labels["nc"][1] == "cloud droplet number concentration"
    assert labels["tke_edmf"] == ("m2 s-2", "prognostic scalar of the pbl option ccpp-tke-edmf")
