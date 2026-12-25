"""The radiation interval by spacing (items 634 and 698 of the 20 Dec 2026 list): fine meshes no longer wait 30 minutes."""
import pytest

from woof.hex import mpas_defaults


@pytest.mark.parametrize("dx, seconds", [(500.0, 600.0), (937.5, 720.0), (1000.0, 720.0), (1250.0, 600.0),
                                         (2000.0, 900.0), (3000.0, 720.0), (4000.0, 720.0),
                                         (5000.0, 1800.0), (15000.0, 1800.0), (None, 1800.0)])
def test_the_radiation_interval_of_a_fine_mesh(dx, seconds):
    """Items 698 and 634: 1 to 4 km meshes refreshed their radiation every 30 minutes."""
    assert mpas_defaults.radiation_seconds_for(dx) == seconds


def test_the_interval_never_moves_the_step_or_breaks_the_class_ladder():
    for dx in range(200, 5000, 7):
        seconds = mpas_defaults.radiation_seconds_for(dx)
        assert 600.0 <= seconds <= 900.0, dx
        step_1800 = mpas_defaults.default_dt_seconds(dx)["dt_seconds"]
        assert mpas_defaults.default_dt_seconds(dx, radiation_seconds=seconds)["dt_seconds"] == step_1800, dx
        assert (seconds / step_1800).is_integer(), dx
        class_step = mpas_defaults.lts_class_clock_dt({"dt_seconds": step_1800, "source": "mesh"}, max_rate=8,
                                                      events={"radiation": seconds})["dt_seconds"]
        assert class_step >= mpas_defaults.lts_class_clock_dt({"dt_seconds": step_1800, "source": "mesh"}, max_rate=8,
                                                              events={"radiation": 1800.0})["dt_seconds"], dx


@pytest.mark.parametrize("dt, seconds", [(20.0, 900.0), (25.0, 600.0), (7.0, 1800.0), (0.25, 900.0)])
def test_a_named_step_takes_the_interval_it_divides(dt, seconds):
    assert mpas_defaults.radiation_seconds_for(3000.0, dt) == seconds


def native(suite, dx, monkeypatch, *flags):
    from woof.hex import forecast_door
    from woof.hex.cli import build_parser
    from woof.hex.mpasphys.forecast_v842 import native_route

    monkeypatch.setattr(forecast_door, "mesh_nominal_dx_m", lambda arguments: dx)
    arguments = build_parser().parse_args(["forecast", "--mesh", "x1.40962", "--hours", "1",
                                           f"--physics-suite={suite}", *flags])
    config, _ = native_route(arguments, default_mode="correct")
    return config.options["config_radtlw_interval"], config.options["config_radtsw_interval"]


@pytest.mark.parametrize("suite, dx, interval", [
    ("convection_permitting", 937.5, "00:12:00"), ("convection_permitting", 3000.0, "00:12:00"),
    ("convection_permitting", 15000.0, "00:30:00"),
    ("hrrrv5", 1000.0, "00:12:00"), ("hrrrv5", 2000.0, "00:15:00"), ("hrrrv5", 4000.0, "00:12:00"),
    ("hrrrv5", 3000.0, "00:15:00"), ("hrrrv5", 1250.0, "00:10:00"),     # NOAA's own deck rows
])
def test_every_suite_route_takes_the_interval_of_its_mesh(suite, dx, interval, monkeypatch):
    """Item 634: hrrrv5 at 1, 2 and 4 km, beyond a factor 1.2 of NOAA's meshes, fell back to 30 minutes."""
    assert native(suite, dx, monkeypatch) == (interval, interval)


def test_a_named_interval_and_exact_mode_keep_theirs(monkeypatch):
    assert native("convection_permitting", 1000.0, monkeypatch, "--radiation-seconds=1800") == ("00:30:00",) * 2
    assert native("convection_permitting", 1000.0, monkeypatch, "--physics-mode=exact") == ("00:30:00",) * 2


def test_a_missing_file_is_left_to_the_doors_own_check(tmp_path):
    """THE BREAKAGE THIS PREVENTS (0.7.15 fold, 21 Dec 2026): the interval read the grid of a run whose static was
    missing, and the run stopped over a timestep instead of naming the file; a regional plan loaded the mesh table."""
    from types import SimpleNamespace
    from woof.hex.mpasphys.forecast_v842 import _radiation_by_spacing
    never = lambda *a, **k: (_ for _ in ()).throw(AssertionError("no interval is chosen yet"))  # noqa: E731
    grid = tmp_path / "grid.nc"; grid.write_bytes(b"a grid")
    text = "&physics\n/\n"
    for named in (dict(mesh=None), dict(mesh="a-mesh", grid=str(grid), static=str(tmp_path / "missing.nc"))):
        config = object()
        assert _radiation_by_spacing(config, text, never, {}, SimpleNamespace(**named)) == (config, text)
