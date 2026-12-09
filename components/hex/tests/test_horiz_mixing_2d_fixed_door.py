"""config_horiz_mixing='2d_fixed' (zero coefficients) is reachable from the front doors (0.7.4 fix: 0.7.3 added the
config branch but both --horiz-mixing choice lists still refused it)."""
import argparse

from woof.hex import forecast_door
from woof.hex.drivers import run_cuda_v841_forecast as driver


def test_the_forecast_door_takes_2d_fixed():
    parser = argparse.ArgumentParser()
    forecast_door.add_forecast_arguments(parser)
    action = next(a for a in parser._actions if "--horiz-mixing" in a.option_strings)
    assert "2d_fixed" in action.choices


def test_the_driver_takes_2d_fixed_and_runs_it_as_off():
    import inspect
    source = inspect.getsource(driver.parse_args)
    assert '"2d_fixed"' in source
    fixed = driver._build_forecast_config(dt_seconds=60.0, horiz_mixing="2d_fixed")
    off = driver._build_forecast_config(dt_seconds=60.0, horiz_mixing="off")
    assert type(fixed) is type(off)
