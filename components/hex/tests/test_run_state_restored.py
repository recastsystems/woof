"""The battery puts back the process-wide run state a test's door or resolver left behind (tests/conftest.py).

THE BREAKAGE THIS PREVENTS (hex 0.7.0 rehearsal, the installed pair's G0 in one serial process, 27 Nov 2026): the
forecast door's store-history knob, a joined host's nccl halo transport and the tempo_edmf resolver's mp_tempo@900
row outlived the tests that made them, and seven later tests that pass alone failed. The two tests below run in file
order: the first leaves each kind of state behind the way those tests did, the second finds none of it.
"""
import os

from woof.hex import compile_memory, species_row

LEFT = {"WOOF_HEX_STORE_HISTORY": "1", "WOOF_HEX_PROCESS_TRANSPORT": "nccl"}
ROW = "test-run-state-restored-mp901"
BEFORE = {name: os.environ.get(name) for name in LEFT}


def test_a_test_leaves_door_knobs_and_an_engine_row_behind():
    for name, value in LEFT.items():
        os.environ[name] = value
    species_row.register_engine_row(species_row.engine_species_row(
        scheme_name=ROW, mp_physics=901, species=("qv", "qc", "nc"), mass_species=("qv", "qc")))
    assert ROW in species_row.registered_engine_rows()
    compile_memory.hold_for_run(12_000)
    compile_memory.share_between(4)


def test_the_next_test_starts_without_them():
    assert {name: os.environ.get(name) for name in LEFT} == BEFORE
    assert ROW not in species_row.registered_engine_rows()
    assert ROW not in species_row.registered_species_rows()
    assert compile_memory.budget_mib(16_384) == 8_192      # no run's price held, shared with nobody
