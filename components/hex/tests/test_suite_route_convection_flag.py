# SPDX-License-Identifier: Apache-2.0
"""``--convection`` on the MPAS suite route (woof.hex.mpasphys.forecast_v842._with_convection_request).

THE BREAKAGE THIS PREVENTS (deep-scheme cost, 2026-12-01): ``--physics-suite hrrrv5 --convection ntiedtke`` ran with
convection off; the flag was accepted and never read on this route."""
import argparse

import pytest

from woof.hex.mpasphys.forecast_v842 import native_route


def _route(**given):
    values = dict(physics_namelist=None, physics_suite="hrrrv5", physics=None, physics_mode="exact",
                  physics_correct_skip=None, physics_profile=None, physics_backend=None, physics_pin_set=None,
                  physics_default_backend=None, init=None, mesh="conus3km", repo=None, dt=None,
                  acoustic_substeps=None, convection="auto")
    values.update(given)
    return native_route(argparse.Namespace(**values), default_mode="exact")


def test_plain_hrrrv5_runs_no_cumulus():
    config, _ = _route()
    assert config.options["config_convection_scheme"] == "off"


@pytest.mark.parametrize("word, scheme", [("ntiedtke", "cu_ntiedtke"), ("gf", "cu_grell_freitas"),
                                          ("cu_grell_freitas_li", "cu_grell_freitas_li")])
def test_the_flag_selects_the_scheme(word, scheme):
    config, _ = _route(convection=word)
    assert config.options["config_convection_scheme"] == scheme


def test_the_flag_and_the_physics_override_agree_or_are_refused():
    config, _ = _route(convection="ntiedtke", physics=["config_convection_scheme=cu_ntiedtke"])
    assert config.options["config_convection_scheme"] == "cu_ntiedtke"
    with pytest.raises(ValueError, match="two cumulus selections"):
        _route(convection="ntiedtke", physics=["config_convection_scheme=cu_grell_freitas_li"])


def test_the_help_names_the_mpas_suite_route():
    """--help called --convection ArWen-route only after the MPAS suite route began to read it (0.7.2)."""
    import argparse
    from woof.hex.forecast_door import add_forecast_arguments
    parser = argparse.ArgumentParser(prog="woof hex forecast")
    add_forecast_arguments(parser)
    text = " ".join(parser.format_help().split())
    assert "An explicit word replaces the convection scheme of the set the run takes" in text
    assert "gf (cu_grell_freitas), ntiedtke (cu_ntiedtke) or an MPAS name" in text
