"""woof hex regional keeps the row's suite when --forecast-arg sets MPAS namelist options or the MPAS backend.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.1 seal, 3 Dec 2026, 52,358-cell 1 km HRRR case): a --forecast-arg that set
--physics=config_pbl_scheme=off and the large-eddy --dynamics flags, and no suite, dropped the region's suite
(convection_permitting), so the forecast ran the forecast door's default suite and stopped at startup.  CPU tier.
"""

from __future__ import annotations

import argparse

from woof.hex.regional_door import _physics_default_flags

LES = ["--dynamics=config_les_model=prognostic_1.5_order", "--dynamics=config_les_surface=varying"]


def _flags(*forecast_arg: str, source: str = "hrrr") -> list[str]:
    return _physics_default_flags(argparse.Namespace(forecast_arg=list(forecast_arg)), source=source, cold=True)


def test_no_forecast_arg_gives_the_row_suite():
    assert _flags() == ["--physics-suite=convection_permitting"]


def test_mpas_namelist_options_keep_the_row_suite():
    flags = _flags("--physics=config_pbl_scheme=off", "--physics=config_convection_scheme=off", *LES)
    assert flags[0] == "--physics-suite=convection_permitting"
    # the large-eddy request also names the scheme the caller left unset off (physics_default._add_les_column_defaults)
    assert flags[1:] == ["--physics=config_pbl_scheme=off", "--physics=config_convection_scheme=off", *LES,
                         "--physics=config_gwdo_scheme=off"]


def test_the_mpas_backend_keeps_the_row_suite():
    assert _flags("--physics-backend=mpasphys", *LES)[0] == "--physics-suite=convection_permitting"


def test_a_named_suite_and_arwen_choices_are_kept_as_given():
    named = ["--physics-suite=hrrrv5", "--physics=config_pbl_scheme=off"]
    assert _flags(*named) == named
    arwen = ["--physics=microphysics=nssl"]
    assert _flags(*arwen) == arwen


def test_a_gfs_cold_start_keeps_its_rule_mode_beside_namelist_options():
    flags = _flags("--physics=config_pbl_scheme=off", source="gfs")
    assert flags[:2] == ["--physics-suite=convection_permitting", "--physics-mode=correct"]
