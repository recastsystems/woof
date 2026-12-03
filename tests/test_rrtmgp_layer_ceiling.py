"""RRTMGP columns deeper than 128 layers (gpuwm 3.0.7).

Up to 3.0.6 every RRTMGP door refused more than 128 layers including the
above-model column, so 127 model levels under a 30 km top (127 + WRF's
4-hPa layers above it) could not run.  The only kernel with fixed
per-layer storage is the stand-alone Planck-source kernel
(``pfrac[128]``); the default route derives the sources in the solver
from a rolling window and compiles its column arrays to the run's layer
count.  What bounds the default route now is the kernels' 32-bit
(column, level, g-point) indices.
"""
import numpy as np
import pytest

from woof.core import rrtmgp


def test_index_extent_is_the_bound():
    rrtmgp.check_index_extent(3125, 2683, 256)
    with pytest.raises(ValueError, match="32-bit indices"):
        rrtmgp.check_index_extent(3125, 2684, 256)
    # Wide chunks reach the bound sooner, at any depth.
    with pytest.raises(ValueError, match="32-bit indices"):
        rrtmgp.check_index_extent(65_536, 128, 256)


def test_standalone_planck_ceiling_is_named_once():
    assert rrtmgp.STANDALONE_PLANCK_MAX_LAYERS == 128
    assert not hasattr(rrtmgp, "MAX_RADIATION_LAYERS")


def test_preflight_prices_127_levels_under_a_30km_top():
    from woof.core.preflight import rrtmgp_workspace_phases

    lw_upper, _ = rrtmgp.rrtmgp_above_model_layer_counts(1100.0)
    assert 127 + lw_upper > 128
    phases = rrtmgp_workspace_phases(127, 3125, p_top=1100.0)
    assert phases
