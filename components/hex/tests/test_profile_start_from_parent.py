"""A region cut from a parent run gets the aerosol its default physics reads (row 14 of the 20 Dec 2026 list).

The storm physics is the default under 10 km from every start.  A start cut from a coarser parent's own frames carries
no aerosol, and the profile refuses a start without one, so the start is completed from the climatology."""
import netCDF4
import pytest

from woof.hex import init_door, init_physics

FLAGS = ["--physics-suite=convection_permitting", "--physics-mode=correct", "--physics-profile=hrrr-like-aerosol"]


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(init_door, "resolve_engine", lambda explicit: "engine")
    monkeypatch.setattr(init_physics, "initialize_species",
                        lambda engine, output, selection, arguments: seen.append((output, selection, arguments)) or {})
    return seen


def start(path, *names):
    with netCDF4.Dataset(str(path), "w") as out:
        out.createDimension("nCells", 2)
        for name in ("qv", *names):
            out.createVariable(name, "f4", ("nCells",))
    return path


def test_a_start_without_aerosol_is_completed_from_the_climatology(tmp_path, calls):
    path = start(tmp_path / "init.nc")
    assert init_physics.complete_profile_start(path, FLAGS, "2026-05-01_18:00:00")["added"] == ["nc", "nifa", "nwfa"]
    output, selection, arguments = calls[0]
    assert output == path and selection["requires_climatology"] and arguments.start_time == "2026-05-01_18:00:00"
    # An aerosol the parent handed on is kept: the engine fills only what the file lacks.
    assert not selection["force_climatology"]


def test_a_start_that_carries_it_and_a_run_that_reads_none_are_left_alone(tmp_path, calls):
    assert init_physics.complete_profile_start(start(tmp_path / "a.nc", "nc", "nifa", "nwfa"), FLAGS, "x") is None
    assert init_physics.complete_profile_start(start(tmp_path / "b.nc"), FLAGS[:1], "x") is None
    assert not calls


def test_the_corridor_command_takes_the_storm_physics_under_10_km():
    from woof.hex.cycle.door import _ensure_physics

    assert _ensure_physics(iter(()), 4000.0) == FLAGS
    assert _ensure_physics(iter(()), 15000.0) == FLAGS[:1]
