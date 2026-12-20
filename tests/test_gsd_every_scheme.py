"""gsd_diagnostics for every microphysics scheme: an NSSL or Morrison member writes the lightning threat.

On 2026-12-10 the NSSL 2-moment and Morrison arms of a sixteen-member storm-scale WOOF-ArWen run were refused
gsd_diagnostics ("hail PSD supports mp_physics 8/28 and TEMPO") and wrote no LTG1/2/3_MAX, so two of sixteen
members had no lightning threat.  The threat, winds, graupel and reflectivity windows read the column state only;
hail size under gsd_diagnostics now comes from the fork table (8/28), TEMPO's PSD (900) or the scheme's own WRF
diag_nwp PSD row (every other scheme with one), so nothing is written that nothing filled.
"""
from dataclasses import replace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.config import RunConfig
from woof.core import hail


def _cfg(mp):
    return RunConfig(nx=6, ny=6, nz=12, dx=3000., dy=3000., dt=20., ztop=12000., run_seconds=3600.,
                     specified=True, gsd_diagnostics=1, moist=True, mp_physics=mp, hailcast_opt=0)


@pytest.mark.parametrize("mp", (10, 18))
def test_an_nssl_or_morrison_arm_takes_gsd_diagnostics(mp):
    from woof.config import validate_run_config
    cfg = validate_run_config(_cfg(mp))
    assert cfg.gsd_diagnostics == 1
    # Its hail comes from its own PSD row; the fork table stays Thompson's.
    assert not hail.gsd_owns_psd(cfg) and hail.psd_parameters(cfg) is not None
    assert {"hail_maxk1", "hail_max2d"} <= set(hail.scratch_shapes(cfg))
    assert hail.gsd_owns_psd(replace(cfg, mp_physics=28)) and hail.gsd_owns_psd(replace(cfg, mp_physics=900))


@requires_gpu
@pytest.mark.parametrize("mp", (10, 18))
def test_an_nssl_or_morrison_member_writes_the_lightning_threat(mp):
    import cupy as cp
    from woof.core.gsd_diagnostics import initialize, update, update_helicity
    from tests.test_gsd_output import _gpu_state
    state, base = _gpu_state()
    cfg = replace(base, mp_physics=mp)
    # Potential temperature falling 6 K a level: the -15 C crossing sits mid-column, where w is 60 m/s.
    levels = cp.arange(state.thb.shape[0], dtype=cp.float32)
    state.thb[...] = (300. - 6. * levels).reshape((-1,) + (1,) * (state.thb.ndim - 1))
    state.w[...] = 60.
    state.w[0] = 0.
    state.w[-1] = 0.
    for name in ("qng", "qnh", "ng", "qh"):
        if getattr(state, name, None) is not None:
            getattr(state, name)[...] = 1.e3 if name.startswith(("qn", "n")) else .001
    initialize(state, cfg)
    hail.initialize(state, cfg)
    update_helicity(state, cfg, history_due=True)
    update(state, cfg, history_due=True)
    hail.update(state, cfg)
    assert float(cp.asnumpy(state.existing_scratch("ltg1_max")).max()) > 0.
    assert float(cp.asnumpy(state.existing_scratch("ltg3_max")).max()) > 0.
    # Hail size comes from the scheme's own PSD row, which reads its number concentrations: this manufactured
    # state carries the Thompson set only, so hail is read from real NSSL and Morrison members at area A instead
    # (HAIL_MAXK1 0.055 m and 0.019 m in their f01 frames, 2026-12-11).
