"""Each correction has one name and one entry, and the suite table hands it to the schemes its entry says it lives in."""
import types

import pytest

from correction_names import repeated, written_names
from woof.hex.mpasphys import driver_v842
from woof.hex.mpasphys.rrfs import fork_corrections
from woof.hex.physics_suites import load_table

TABLES = ((driver_v842, "CORRECTIONS_V842"), (fork_corrections, "FORK_CORRECTIONS"))


@pytest.mark.parametrize("module, table", TABLES)
def test_no_name_is_given_twice(module, table):
    # Breakage prevented: two fixes written under one name; the later entry replaces the earlier one without a word, and
    # the run record and --physics-correct-skip then speak of one fix and mean two.
    names = written_names(module, table)
    assert names and repeated(names) == []
    assert set(names) == set(getattr(module, table))


def test_a_repeated_name_is_found(monkeypatch):
    text = "S = {'WB6': 3}\nT = M({'WB6': 1, 'WB7': 2, **S})\n"
    monkeypatch.setattr("inspect.getsource", lambda module: text)
    assert repeated(written_names(types.SimpleNamespace(__name__="two"), "T")) == ["WB6"]


def declared(key):
    for slot, row in load_table()[key]["slots"].items():
        for scheme, entry in (row.get("cuda_entries") or {}).items():
            names = list(entry.get("corrections", ()))
            assert repeated(names) == [], (key, slot, scheme)
            yield slot, scheme, set(names)


def test_the_mpas_suites_hand_each_fix_to_the_schemes_its_entry_names():
    for slot, scheme, names in declared("mpasphys_v842"):
        entry = {name for name, row in driver_v842.CORRECTIONS_V842.items()
                 if slot in row["slots"] and (row["slots"][slot] is None or scheme in row["slots"][slot])}
        assert names == entry, (slot, scheme)


def module(key, slot, scheme):
    return driver_v842.load_table()[key]["slots"][slot]["cuda_entries"][scheme]["module"]


@pytest.mark.parametrize("key", ["mpasphys_rrfs", "mpasphys_rrfs_44c0849"])
def test_the_rrfs_suites_hand_each_fix_to_the_schemes_its_entry_names(key):
    for slot, scheme, names in declared(key):
        entry = {name for name, row in fork_corrections.FORK_CORRECTIONS.items()
                 if row["slot"] == slot and scheme in row["schemes"]
                 and module(key, slot, scheme) in row.get("modules", (module(key, slot, scheme),))}
        assert names == entry, (slot, scheme)
