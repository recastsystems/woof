"""A run larger than its card, with the rest in the machine's own memory (woof.hex.host_memory)."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from woof.hex import forecast_door, host_memory

GIB = 1 << 30


@dataclass(frozen=True)
class Verdict:
    required_bytes: int
    free_bytes: int
    admitted: bool = False


def _cupy(pages=True, hip=False, card=32 * GIB):
    made = SimpleNamespace(allocator=None)
    pool = lambda source: SimpleNamespace(source=source, malloc=object())
    return SimpleNamespace(
        _default_memory_pool=pool("device"), made=made,
        cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=hip, memGetInfo=lambda: (0, card)), malloc_managed="shared",
                             MemoryPool=pool,
                             Device=lambda: SimpleNamespace(attributes={"ConcurrentManagedAccess": int(pages)}),
                             set_allocator=lambda malloc: setattr(made, "allocator", malloc)))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in (host_memory.SWITCH, *host_memory.SMALLER):
        monkeypatch.setenv(name, "")       # restored after the test, whatever the code under test sets
        monkeypatch.delenv(name)


def test_a_run_that_fits_or_did_not_ask_is_left_alone(monkeypatch):
    cp, short, fits = _cupy(), Verdict(30 * GIB, 20 * GIB), Verdict(10 * GIB, 20 * GIB, True)
    assert host_memory.admit(short, cp=cp, host_free=100 * GIB) is short
    monkeypatch.setenv(host_memory.SWITCH, "on")
    assert host_memory.admit(fits, cp=cp, host_free=100 * GIB) is fits
    assert cp.made.allocator is None


def test_the_rest_of_the_run_stays_in_the_machines_memory(monkeypatch):
    """473: a run larger than its card was refused whatever memory the machine had."""
    monkeypatch.setenv(host_memory.SWITCH, "on")
    cp, said = _cupy(), []
    verdict = host_memory.admit(Verdict(30 * GIB, 20 * GIB), cp=cp, host_free=100 * GIB, say=said.append)
    assert verdict.admitted and "10,240 MiB of it stays" in said[0]
    assert cp._default_memory_pool.source == "shared" and cp.made.allocator is cp._default_memory_pool.malloc
    import os
    assert host_memory.wanted() and all(os.environ[name] == value for name, value in host_memory.SMALLER.items())


@pytest.mark.parametrize("cp, host, words", [
    (_cupy(pages=False), 100 * GIB, "Windows"), (_cupy(hip=True), 100 * GIB, "CUDA cards"),
    (_cupy(), 12 * GIB, "needs 10,240 MiB beside the card"), ])
def test_what_cannot_hold_it_says_so(monkeypatch, cp, host, words):
    monkeypatch.setenv(host_memory.SWITCH, "on")
    with pytest.raises(ValueError, match=words):
        host_memory.admit(Verdict(30 * GIB, 20 * GIB), cp=cp, host_free=host)
    assert cp.made.allocator is None


def test_the_refusal_names_it_and_the_flag_is_a_forecasts(monkeypatch):
    monkeypatch.setattr(host_memory, "offered", lambda: True)
    words = forecast_door.one_card_refusal(mesh="m", cells=100_000, levels=59, suite="hrrrv5", free=20 * GIB, total=32 * GIB,
                                           required=30 * GIB, peak=27 * GIB, priced=lambda fraction: 27 * GIB,
                                           run_margin=0.1, regional=True)
    assert "--host-memory on" in words
    import argparse
    parser = argparse.ArgumentParser()
    forecast_door.add_forecast_arguments(parser)
    assert next(a for a in parser._actions if "--host-memory" in a.option_strings).default == "auto"


@pytest.mark.parametrize("card, free, cp, host, taken", [
    (24, 23, _cupy(card=24 * GIB), 100, True),        # an idle 24 GB card: it could never hold 30 GB
    (32, 20, _cupy(card=32 * GIB), 100, False),       # 12 GB of a 32 GB card in use: room promised to another run
    (24, 16, _cupy(card=24 * GIB), 100, False),       # 8 GB of a 24 GB card in use: somebody else's card
    (24, 23, _cupy(card=24 * GIB, pages=False), 100, False),
    (24, 23, _cupy(card=24 * GIB), 6, False)])        # 7 GB to put beside the card, 4.8 GB the machine may give
def test_a_card_that_could_never_hold_the_run_takes_it_by_itself(monkeypatch, card, free, cp, host, taken):
    """556: a 60 km default globe on a 24 GB card was refused by a plain command."""
    monkeypatch.setenv(host_memory.SWITCH, "auto")
    said, short = [], Verdict(30 * GIB, free * GIB)
    verdict = host_memory.admit(short, cp=cp, host_free=host * GIB, say=said.append)
    assert verdict.admitted is taken and (cp.made.allocator is not None) is taken
    if taken:
        assert "could not hold it even empty" in said[0] and "--host-memory off" in said[0]
    else:
        assert verdict is short and not said
    monkeypatch.setenv(host_memory.SWITCH, "off")
    assert host_memory.admit(Verdict(30 * GIB, 23 * GIB), cp=_cupy(card=24 * GIB), host_free=100 * GIB).admitted is False


def test_a_card_that_cannot_be_read_is_refused_as_before(monkeypatch):
    monkeypatch.setenv(host_memory.SWITCH, "auto")
    def unreadable():
        raise RuntimeError("no CUDA-capable device is detected")
    cp = _cupy(card=24 * GIB)
    cp.cuda.Device = unreadable
    short = Verdict(30 * GIB, 23 * GIB)
    assert host_memory.admit(short, cp=cp, host_free=100 * GIB) is short
    monkeypatch.setenv(host_memory.SWITCH, "on")
    with pytest.raises(ValueError, match="could not read the card"):
        host_memory.admit(short, cp=cp, host_free=100 * GIB)


def test_ensemble_members_do_not_take_it_by_themselves():
    assert forecast_door.host_memory_switch(SimpleNamespace(host_memory="auto", members=None)) == "auto"
    assert forecast_door.host_memory_switch(SimpleNamespace(host_memory="auto", members="4")) == "off"
    assert forecast_door.host_memory_switch(SimpleNamespace(host_memory="on", members="4")) == "on"
    assert forecast_door.host_memory_switch(SimpleNamespace()) == "off"
