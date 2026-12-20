# SPDX-License-Identifier: Apache-2.0
"""The coupled ocean's sea ice in brackish water, on the fused tripolar step that ``--coupled-ocean-sea-ice mevp``
runs on a card.

THE BREAKAGE THIS PREVENTS: gpuwm-global gave new basal and frazil ice a fixed salinity (7 and 4 psu).  In
coastal water fresher than that (Ob Bay at 5.6 psu, a river mouth at 2 psu) the water freezes above the new ice's
melting point, the new ice's enthalpy fell to its 1 J m-3 floor, and one 900 s step grew tens of kilometres of ice
in a cell.  gpuwm-global 0.5.2 bounds the new ice's salinity at half the water's in the NumPy SeaIceMEVP and in the
fused kernel of ``_fused_step_kernels.py``; the tripolar default on a card (the coupler's path) runs the fused
kernel, which the package's own bound test (NumPy) does not reach.  This test builds the sea ice the way the
coupler's ``OceanStepper`` does (``coupled_params(grid, 900, sea_ice="mevp")`` into ``OceanModel``), with the
switches as a plain coupled run leaves them, checks that the step takes the fused thermodynamics, and holds one
step's ice volume change under 5 cm, the bound of gpuwm-global's
``test_mevp_brackish_water_basal_and_frazil_growth_bounded``.  With the fused bound taken out of the installed
gpuwm-global 0.5.2 both cases fail (2 psu: 173,069 m of ice in the step, RTX 4090, 9 Dec 2026).

Skips without cupy, a CUDA device or gpuwm-global (``woof hex[ocean]``).
"""
from __future__ import annotations

import numpy as np
import pytest

SWITCHES = ("GPUWM_OCEAN_FAST_CUDA", "ARWEN_OCEAN_MIXED_PREC", "ARWEN_GLOBAL_TURBO", "GPUWM_WRF_EXACT",
            "GPUWM_NUMERICS")


@pytest.mark.gpu
@pytest.mark.parametrize("s_brackish", [5.57, 2.0])
def test_coupled_mevp_fused_step_brackish_growth_bounded(monkeypatch, s_brackish):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:  # pragma: no cover - no driver
        pytest.skip("no CUDA device")
    pytest.importorskip("arwen_global.ocean_dyn.exchange")
    from woof.globe.ocean_dyn import _fused_step_kernels as FK
    from woof.globe.ocean_dyn.exchange import coupled_params
    from woof.globe.ocean_dyn.model import OceanModel
    from woof.globe.ocean_dyn.tripolar import idealized_tripolar

    # the switches as a plain coupled run has them: the fused step is the tripolar default on a card
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    calls = []
    fused_thermo = FK.ice_thermo_cuda

    def counted(*a, **k):
        calls.append(1)
        return fused_thermo(*a, **k)

    monkeypatch.setattr(FK, "ice_thermo_cuda", counted)

    grid = idealized_tripolar(nx=72, ny_south=6, ny_merc=26, ny_bipolar=14, nz=4, pole_island_deg=6.0)
    params = coupled_params(grid, 900.0, sea_ice="mevp")
    ice = OceanModel(grid, params, cp, targets=None).sea_ice_model
    assert ice is not None and ice.fast_cuda, "the coupled tripolar sea ice did not take the fused step"

    wet = np.asarray(grid.wet, dtype=bool)
    ny, nx = grid.ny, grid.nx
    a0 = np.zeros((5, ny, nx))
    v0 = np.zeros_like(a0)
    a0[2] = np.where(wet, 0.8, 0.0)
    v0[2] = np.where(wet, 1.2, 0.0)
    st = ice.new_state(a_cat=a0, v_cat=v0, t_ice_c=-10.0)
    W = lambda x: cp.asarray(np.where(wet, x, 0.0))  # noqa: E731
    fc = {
        "t_ocn_c": W(-0.054 * s_brackish - 0.01),
        "s_ocn": cp.asarray(np.where(wet, s_brackish, 34.0)),
        "f_sw_down": W(0.0),
        "f_lw_down": W(180.0),
        "t_air_c": W(-15.0),
        "q_sens_lat_up": W(0.0),
        "frazil_j_m2": W(1.0e5),
    }
    st1, dg = ice.step(st, fc)
    assert calls, "the step did not run the fused thermodynamics kernel"

    ivc = cp.asnumpy(cp.asarray(dg["ice_vol_change_m"]))
    assert np.isfinite(ivc).all()
    grow = float(np.max(np.abs(ivc[wet])))
    assert grow < 0.05, f"unphysical brackish ice growth on the fused step: {grow} m in one 900 s step"
    v1 = cp.asnumpy(cp.asarray(st1["v_cat"]).sum(axis=0))
    assert np.isfinite(v1).all() and float(v1[wet].max()) < 1.2 + 0.05, float(v1[wet].max())
