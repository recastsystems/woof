"""The option catalogue does not depend on the machine that generates it: the thread options of `moving` are a word."""
import os

from woof.hex.hillclimb import options as O


def test_the_thread_options_of_moving_are_the_same_on_every_machine(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2}, raising=False)
    fresh, shipped = O.generate()["options"], O.load()["options"]
    named = sorted(option_id for option_id, row in fresh.items()
                   if row["source"].get("dest") in O.MACHINE_CORE_DEFAULTS
                   and row["source"].get("door", "").startswith("woof hex moving"))
    assert len(named) >= 4
    assert all(fresh[option_id]["default"] == O.PROCESSORS_DEFAULT for option_id in named)
    assert {option_id: shipped[option_id] for option_id in named} == {option_id: fresh[option_id] for option_id in named}
