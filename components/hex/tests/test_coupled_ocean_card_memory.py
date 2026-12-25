"""The coupled ocean is in the card check. THE BREAKAGE IT PREVENTS (0.7.6 to 0.7.13): a 120 km run coupled to the 1 degree
ocean held 13,674 MiB against 11,573 MiB predicted plus 1,539 MiB of margin, so a card between the two was admitted."""
import json

import numpy as np
import pytest

from woof.hex import ocean_memory as om

MIB = 1 << 20


@pytest.fixture
def coupled(tmp_path, monkeypatch):
    def write(rows=270, columns=360, levels=75, device=None):
        path = tmp_path / "grid.npz"
        np.savez(path, kmt=np.zeros((rows, columns), np.int32), z_edges_m=np.arange(levels + 1.0))
        monkeypatch.setenv("WOOF_HEX_OCEAN_MODE", "coupled")
        from woof.hex.ocean_coupled import ENV
        monkeypatch.setenv(ENV, json.dumps({"grid": str(path), "device": device}))
        return path
    return write


def test_the_measured_pair_is_covered(coupled):
    assert om.grid_points(coupled()) == om.MEASURED_POINTS
    need = om.on_card(0)
    assert 13_674 - 11_734 <= need / MIB <= 1.11 * (13_674 - 11_734)
    # The door's price of the atmosphere alone, with the ocean added, holds what the coupled run held.
    assert 11_573 * MIB + need >= 13_674 * MIB
    # The 1/4 degree ocean ran out under a 28 GiB limit.
    assert om.ocean_bytes(1440 * 1080 * 75, margin=0.0) > 28 * 1024 * MIB


def test_it_is_counted_on_the_card_that_runs_it(coupled, monkeypatch):
    coupled()
    assert om.on_card(2, first=2) and not om.on_card(3, first=2)
    coupled(device=1)
    assert om.on_card(1) and not om.on_card(0)
    assert om.own_card_refusal([0], lambda card: 1024 * MIB).startswith("--coupled-ocean-device 1: the coupled ocean")
    assert om.own_card_refusal([0], lambda card: 8192 * MIB) is None
    assert om.own_card_refusal([0, 1], lambda card: 0) is None    # a card the atmosphere runs on has its own check
    monkeypatch.setenv("WOOF_HEX_OCEAN_MODE", "prescribed")
    assert om.selected() == (None, 0)


def test_both_routes_ask_for_it(coupled, tmp_path, monkeypatch):
    from argparse import Namespace
    from types import SimpleNamespace

    from netCDF4 import Dataset

    from woof.hex import device_admission as memory, forecast_door as door

    request = SimpleNamespace(tc_climate=None, model=SimpleNamespace(levels=55, card=None), physics_resolution=None)
    assert door.run_allowance_bytes(request) == 0
    init = tmp_path / "init.nc"
    with Dataset(init, "w") as dataset:
        dataset.createDimension("nCells", 40_962)
        dataset.createDimension("nVertLevels", 55)
    monkeypatch.setattr(door, "read_card_profile", lambda: memory.KNOWN_CARDS["24gib-128sm"])
    monkeypatch.setattr(door, "measure_device_memory", lambda: (24_076 * MIB, 24_564 * MIB))

    def ask():
        return door.admit_native_device(Namespace(init=init, out=tmp_path / "forecast", mesh="x1.40962"),
                                        Namespace(suite="mesoscale_reference")).required_bytes

    alone = ask()
    coupled()
    assert door.run_allowance_bytes(request) == om.on_card(0)
    assert ask() == alone + om.on_card(0)
