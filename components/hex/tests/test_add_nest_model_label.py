"""The add-nest door names the model that drove the nest on the nest's maps (0.7.6 walk, fresh-regional labels).

THE BREAKAGE: the nest maps of `woof hex add-nest` said "WOOF" and "source: WOOF 3.0.13" (the engine's own label)
where the parent's maps said "hex"; gpuwm 3.0.14 stamps GPUWM_MODEL_LABEL / WOOF_MODEL_VERSION on every frame."""
from __future__ import annotations

from woof.hex import __version__, add_nest_door


def test_the_nest_sim_carries_the_hex_label_and_version(monkeypatch) -> None:
    monkeypatch.delenv("GPUWM_MODEL_LABEL", raising=False)
    monkeypatch.delenv("WOOF_MODEL_VERSION", raising=False)
    env = add_nest_door.nest_sim_env()
    assert env["GPUWM_MODEL_LABEL"] == "hex"
    assert env["WOOF_MODEL_VERSION"] == f"{__version__} WOOF-ArWen nest"
    assert env[add_nest_door.NEST_GRID_NAME_ENV] == add_nest_door.NEST_GRID_NAME
    # The engine's rule for the label: at most 32 printable characters, no '|'.
    for value in (env["GPUWM_MODEL_LABEL"], env["WOOF_MODEL_VERSION"]):
        assert len(value) <= 32 and "|" not in value and value.isprintable()


def test_a_label_the_caller_set_wins(monkeypatch) -> None:
    monkeypatch.setenv("GPUWM_MODEL_LABEL", "my centre")
    monkeypatch.setenv("WOOF_MODEL_VERSION", "trial 4")
    env = add_nest_door.nest_sim_env()
    assert env["GPUWM_MODEL_LABEL"] == "my centre" and env["WOOF_MODEL_VERSION"] == "trial 4"
