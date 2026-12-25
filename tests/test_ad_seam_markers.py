# SPDX-License-Identifier: Apache-2.0
"""Every adjoint seam marks the function its name says.

A seam (woof.core.ad_seams.seam) is named ``<module>.<qualname>`` of the function it wraps, and the regional adjoint's
recorder (woof.ad.regional.seams) differentiates that function by the name. THE BREAKAGE THIS PREVENTS: a helper
inserted between a ``@_ad_seam(...)`` line and its ``def`` takes the marker; the function the name promises then runs
unmarked inside a recorded window. On 1 Dec 2026 a lid-bound change (feat/308-gfsv17-vertical-127-80km f8e18f1495)
moved 'rrtmgp.RRTMGPRadiation.__call__' onto RRTMGPRadiation._present_tables and 'rrtmgp._interface_temperatures' onto
_gas_table_bounds; every seam test still passed and the forward did not change.
"""
from __future__ import annotations

import importlib

#: The modules that mark seams (every ``from woof.core.ad_seams import seam`` in woof).
SEAM_MODULES = ("woof.core.state", "woof.core.microphysics", "woof.core.surface_humidity", "woof.core.dycore",
                "woof.core.rrtmgp", "woof.core.moist", "woof.ingest.lateral_bc", "woof.ingest.lateral_outflow")


def test_every_seam_marks_the_function_its_name_says():
    for module in SEAM_MODULES:
        importlib.import_module(module)
    from woof.core.ad_seams import _NAMES
    assert _NAMES, "no seam was marked: the module list above is stale"
    # Names under "test." and "tests." are registered by other tests' local functions (tests/test_ad_regional_seams.py,
    # tests/test_ensemble_batch_physics.py) into the same process-wide registry; in one pytest session with them this
    # test read them as misplaced markers.
    wrong = {name: qualname for name, qualname in _NAMES.items()
             if not name.startswith(("test.", "tests.")) and name.split(".", 1)[1] != qualname}
    assert not wrong, f"seam markers on the wrong function (name -> function it marks): {wrong}"
