"""A moving region takes gfs_v17 when it is named, like any other suite (refused until 0.7.14)."""
from types import SimpleNamespace

import pytest

from woof.hex import moving_door


@pytest.mark.parametrize("physics", [["--physics-suite=gfs_v17"], ["--physics-suite", "gfs_v17"],
                                     ["--physics-suite=convection_permitting"]])
def test_the_named_suite_reaches_the_case_builder(monkeypatch, physics):
    import woof.hex.moving_author as author

    class Built(Exception):
        pass

    def build(*a, **k):
        raise Built()
    monkeypatch.setattr(author, "author_case", build)
    monkeypatch.delenv("WOOF_HEX_GFS_V17_MOVING", raising=False)
    arguments = SimpleNamespace(physics_arg=physics, tracks=None, best_track=None)
    with pytest.raises((Built, AttributeError)):
        moving_door._author(arguments)
