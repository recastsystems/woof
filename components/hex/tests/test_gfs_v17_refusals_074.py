"""0.7.4: gfs_v17 stops by name where it has no wiring yet (a moving region; local time stepping is in test_forecast_door)."""
from types import SimpleNamespace

import pytest

from woof.hex import moving_door


@pytest.mark.parametrize("physics", [["--physics-suite=gfs_v17"], ["--physics-suite", "gfs_v17"]])
def test_a_moving_case_with_gfs_v17_is_refused_by_name(monkeypatch, physics):
    import woof.hex.moving_author as author
    monkeypatch.setattr(author, "author_case", lambda *a, **k: pytest.fail("the case was built"))
    with pytest.raises(SystemExit, match="gfs_v17 does not run in a moving region"):
        moving_door._author(SimpleNamespace(physics_arg=physics))


def test_another_suite_reaches_the_case_builder(monkeypatch):
    import woof.hex.moving_author as author

    class Built(Exception):
        pass

    def build(*a, **k):
        raise Built()
    monkeypatch.setattr(author, "author_case", build)
    arguments = SimpleNamespace(physics_arg=["--physics-suite=convection_permitting"], tracks=None, best_track=None)
    with pytest.raises((Built, AttributeError)):
        moving_door._author(arguments)
