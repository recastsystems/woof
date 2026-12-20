"""--pbl-cadence on the MPAS suite route is refused by name, not ignored (0.7.10).

THE BREAKAGE THIS PREVENTS (16 Dec 2026): the suite route returns before resolve_request, the only reader of
--pbl-cadence, so `--pbl-cadence 40` ran MYNN, the surface layer and the land surface every step and no receipt named
the flag.
"""
from __future__ import annotations

import inspect

from woof.hex import forecast_door


def test_the_suite_route_refuses_an_explicit_pbl_cadence_before_it_returns():
    body = inspect.getsource(forecast_door._run_forecast)
    refusal = body.index("the MPAS suite route takes its PBL interval from")
    assert body.index('getattr(arguments, "tc_climate", None) is not None') < refusal
    assert body.index("bind_door_iau(arguments, native_text)") > refusal
    assert '!= "auto"' in body[body.index("_pbl_cadence = getattr(arguments, \"pbl_cadence\", None)"):refusal]

