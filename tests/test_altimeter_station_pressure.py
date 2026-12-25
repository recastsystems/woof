"""The station pressure in the observation tables is the one the station measured."""

import pytest

from woof.obs import neutral_table as nt


@pytest.mark.parametrize("elevation_m, station_pa", [
    (1656.0, 81_000.0), (1656.0, 84_500.0), (2218.0, 76_000.0), (365.0, 95_410.0), (0.0, 99_000.0)])
def test_the_altimeter_setting_gives_back_the_station_pressure(elevation_m, station_pa):
    """The setting is reduced through the pressure altitude of the station pressure (ASOS User's Guide)."""
    k = 1.0 / nt.ISA_EXPONENT
    setting_pa = nt.ISA_SEA_LEVEL_PA * (
        (station_pa / nt.ISA_SEA_LEVEL_PA) ** k + nt.ISA_LAPSE_K_M * elevation_m / nt.ISA_SEA_LEVEL_K
    ) ** nt.ISA_EXPONENT
    assert nt._altimeter_station_pa(setting_pa / nt.INHG_TO_PA, elevation_m) == pytest.approx(station_pa, abs=0.01)
