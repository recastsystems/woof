"""verify-mpas proves model output: the door's product store and its run metadata are not output streams.
Fails before (hand-070l, 27 Nov 2026): the clean-install headline deck compared 650,457,072 words with 0 differing
and went RED on meta/zgrid.nc and a store keep's working file."""
from pathlib import Path

from woof.hex import verify_mpas


def test_the_proof_runs_without_the_store_unless_the_deck_names_it():
    base = ["woof hex", "forecast", "--init", "{init}"]
    assert verify_mpas.proof_no_store(base) == [*base, "--no-store"]
    assert verify_mpas.proof_no_store([*base, "--store"]) == [*base, "--store"]
    assert verify_mpas.proof_no_store([*base, "--no-store"]) == [*base, "--no-store"]


def test_the_runs_vertical_grid_is_not_an_extra_stream(tmp_path):
    from woof.hex.run_vertical import VERTICAL_FILE
    assert verify_mpas.door_run_metadata(tmp_path) == {(tmp_path / VERTICAL_FILE).resolve()}
    # anything else the door writes is still an extra stream
    assert (tmp_path / "products" / "x.nc").resolve() not in verify_mpas.door_run_metadata(tmp_path)


def test_the_verifier_applies_both():
    import inspect
    source = inspect.getsource(verify_mpas)
    assert "run_command = proof_no_store(run_command)" in source
    assert "- door_run_metadata(out)" in source


def test_a_deck_names_the_hex_door_as_it_is_typed():
    rest = ["forecast", "--physics-namelist", "{namelist}", "--streams", "{streams}", "--init", "{init}", "--out", "{out}"]
    for door in (["woof", "hex"], ["woof hex"], ["gpuwm-hex"]):
        command = verify_mpas.door_command([*door, *rest])
        assert command == ["woof hex", *rest]
        verify_mpas.validate_model_command(command)
    assert "command = door_command(deck.get" in __import__("inspect").getsource(verify_mpas)
