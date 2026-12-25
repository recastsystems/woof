"""woof hex regional keeps the row's suite when --forecast-arg sets MPAS namelist options or the MPAS backend.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.1 seal, 3 Dec 2026, 52,358-cell 1 km HRRR case): a --forecast-arg that set
--physics=config_pbl_scheme=off and the large-eddy --dynamics flags, and no suite, dropped the region's suite
(convection_permitting), so the forecast ran the forecast door's default suite and stopped at startup.  CPU tier.
"""

from __future__ import annotations

import argparse

from woof.hex.regional_door import _physics_default_flags

LES = ["--dynamics=config_les_model=prognostic_1.5_order", "--dynamics=config_les_surface=varying"]


DEFAULT = ["--physics-suite=convection_permitting", "--physics-mode=correct", "--physics-profile=hrrr-like-aerosol"]


def _flags(*forecast_arg: str, fine_dx_m: float = 1000.0) -> list[str]:
    return _physics_default_flags(argparse.Namespace(forecast_arg=list(forecast_arg)), fine_dx_m)


def test_no_forecast_arg_gives_the_default_set():
    assert _flags() == DEFAULT


def test_mpas_namelist_options_keep_the_default_set():
    picks = ["--physics=config_pbl_scheme=off", "--physics=config_convection_scheme=off", *LES]
    # the large-eddy request also names the scheme the caller left unset off (physics_default._add_les_column_defaults)
    assert _flags(*picks) == [*picks, *DEFAULT, "--physics=config_gwdo_scheme=off"]


def test_the_mpas_backend_keeps_the_default_set():
    assert set(DEFAULT) <= set(_flags("--physics-backend=mpasphys", *LES))


def test_the_spacing_is_the_regions_own():
    """A region with no --fine-dx-m takes its table row's spacing (937.5 m), and one of 12 km keeps the plain suite."""
    from woof.hex.cli import build_parser

    asked = ["regional", "--work-dir", "unused", "--point", "40,-98", "--cycle", "2026-12-09T00", "--source", "hrrr"]
    assert _physics_default_flags(build_parser().parse_args(asked)) == DEFAULT
    assert _physics_default_flags(build_parser().parse_args([*asked, "--fine-dx-m", "12000"])) == DEFAULT[:1]


def test_a_named_suite_and_arwen_choices_are_kept_as_given():
    named = ["--physics-suite=hrrrv5", "--physics=config_pbl_scheme=off"]
    assert _flags(*named) == named
    arwen = ["--physics=microphysics=nssl"]
    assert _flags(*arwen) == arwen


def test_the_default_mode_and_profile_stay_beside_namelist_options():
    assert _flags("--physics=config_pbl_scheme=off")[1:] == DEFAULT
