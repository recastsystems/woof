# SPDX-License-Identifier: Apache-2.0
"""--compiled-model regional-moist (EXPERIMENTAL) on a card without the room it needs: refused by name before the
model is built, and a step that runs out of card memory stops with the door's named error, not a CuPy traceback.
No GPU: the card's free memory and the handlers are stand-ins."""
from __future__ import annotations

import argparse
import sys
import types

import pytest

from woof.hex import ad_doors as d
from woof.hex.ad.compiled import door as cd
from woof.hex.ad.compiled import regional_moist_door as rd

MIB = 2**20


def _init(path, cells: int, levels: int):
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(str(path), "w") as ds:   # dimensions only: _build reads the sizes
        ds.createDimension("nCells", cells)
        ds.createDimension("nEdges", 3 * cells)
        ds.createDimension("nVertLevels", levels)
    return path


def _fake_cupy(free_mib: int, total_mib: int) -> types.ModuleType:
    cp = types.ModuleType("cupy")
    runtime = types.SimpleNamespace(memGetInfo=lambda: (free_mib * MIB, total_mib * MIB))
    cp.cuda = types.SimpleNamespace(runtime=runtime)
    return cp


def _args(tmp_path, cells=30120, levels=59) -> argparse.Namespace:
    init = _init(tmp_path / "init.nc", cells, levels)
    return argparse.Namespace(steps=45, case=None, dt=20.0, grid=str(init), init=str(init), compiled_start=None,
                              compiled_card_mib=None, inner_physics=None, card=0)


def test_a_16_gb_card_is_refused_by_name_before_the_model_is_built(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", _fake_cupy(15_610, 16_303))
    monkeypatch.setattr(cd, "_use_card", lambda args: 0)

    def went_on(*a, **k):
        raise AssertionError("went past the card check")
    monkeypatch.setattr(cd, "_host_available", went_on)
    need = rd.card_need(30120, 59)
    with pytest.raises(rd.RegionalRefusal) as caught:
        rd._build(_args(tmp_path), "adjoint-test")
    said = str(caught.value)
    assert f"{need / MIB:,.0f} MiB of card memory" in said            # the price (27,020 MiB)
    assert "card 0 has 15,610 MiB free" in said                         # the card in hand
    assert "23,860 MiB" in said and "32 GB card" in said                # the measurement it is scaled from
    assert "fewer --steps does not lower it" in said


def test_a_card_with_the_room_goes_on_past_the_card_check(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", _fake_cupy(31_000, 32_607))
    monkeypatch.setattr(cd, "_use_card", lambda args: 0)

    class Past(Exception):
        pass

    def past(*a, **k):
        raise Past
    monkeypatch.setattr(cd, "_host_available", past)
    with pytest.raises(Past):
        rd._build(_args(tmp_path), "adjoint-test")


@pytest.mark.parametrize("door,fn", [("adjoint-test", "run_adjoint_test"), ("sensitivity", "sensitivity")])
def test_the_refusal_reaches_the_user_as_the_doors_error(tmp_path, monkeypatch, door, fn):
    monkeypatch.setitem(sys.modules, "cupy", _fake_cupy(15_610, 16_303))
    monkeypatch.setattr(cd, "_use_card", lambda args: 0)
    monkeypatch.setattr(rd, fn, lambda args: rd._build(args, door))
    with pytest.raises(d.AdDoorError, match=r"15,610 MiB free.*Nothing ran"):
        cd._regional_call(door, fn, _args(tmp_path))


class OutOfMemoryError(MemoryError):
    """CuPy's own class is a MemoryError raised from module cupy.cuda.memory."""


OutOfMemoryError.__module__ = "cupy.cuda.memory"


@pytest.mark.parametrize("error", [
    OutOfMemoryError("Out of memory allocating 85,598,208 bytes (allocated so far: 12,495,539,712 bytes)."),
    MemoryError("compiled reverse: a snapshot of 85,598,208 bytes does not fit beside the 12,495,539,712 bytes held"),
])
@pytest.mark.parametrize("door,fn", [("adjoint-test", "run_adjoint_test"), ("sensitivity", "sensitivity")])
def test_a_step_that_runs_out_of_card_memory_stops_by_name(monkeypatch, error, door, fn):
    def oom(args):
        raise error
    monkeypatch.setattr(rd, fn, oom)
    with pytest.raises(d.CardMemoryError) as caught:
        cd._regional_call(door, fn, argparse.Namespace())
    said = str(caught.value)
    assert said.startswith(f"{door} --reverse compiled --compiled-model regional-moist: stopped, the card ran out")
    assert "85,598,208 bytes" in said and "23,860 MiB" in said and "No receipt was written" in said


def test_host_memory_is_not_called_the_card(monkeypatch):
    def oom(args):
        raise MemoryError("Unable to allocate 4.00 GiB")
    monkeypatch.setattr(rd, "sensitivity", oom)
    with pytest.raises(d.AdDoorError, match="host memory ran out") as caught:
        cd._regional_call("sensitivity", "sensitivity", argparse.Namespace())
    assert not isinstance(caught.value, d.CardMemoryError)
