"""The cloud ice of convection beside a cloud scheme that has none (Kessler 1, WSM3 3, Eta-Ferrier 95).

The two Tiedtke schemes (cu_physics 6 and 16) and CAM's Zhang-McFarlane (7) hand their detrained cloud on as water and ice.  WRF stores
the ice only where the run has a field for it (F_QI) and drops it otherwise.

THE BREAKAGE THIS PREVENTS (24 December 2026): beside such a cloud scheme the water of every anvil left the forecast: the column had
given it up as vapour, it did not rain and no cloud received it.

:func:`into_cloud` gives it to the cloud field, by the rule Kain-Fritsch has in WRF for the same case (module_cu_kfeta.F, its
"warm rain" and "simple ice" branches).  WSM3's cloud below 0 C is ice, so there the liquid part gives its heat of fusion to
the air; the other schemes' cloud is liquid, so the ice part takes it back.  It belongs to finding WB4 (convection's water is the
column's water) and to its keys; ``physics.mode = "exact"`` and GPUWM_WRF_EXACT=1 turn them off and drop the ice as WRF does.
"""
from __future__ import annotations

import numpy as np

#: Heat of fusion (J/kg) and of dry air (J/kg/K) as module_cu_kfeta.F has them for this rule.
FUSION, CP = np.float32(3.339e5), np.float32(1005.7)

#: Cloud schemes whose one cloud field is ice below 0 C.
COLD_CLOUD_IS_ICE = (3,)


def into_cloud(rates, *, temperature, exner, qv, cfg) -> None:
    """Take ``rqicuten`` out of ``rates`` (a dict of arrays, changed in place) and add its water and heat to the cloud."""
    ice = rates.pop("rqicuten")
    key = "ntiedtke_dry_mass_coupling" if int(cfg.cu_physics) == 16 else "cumulus_dry_mass_coupling"
    if not getattr(cfg, key, False):
        return
    frozen = -ice
    if int(cfg.mp_physics) in COLD_CLOUD_IS_ICE:
        frozen = np.where(temperature < np.float32(273.15), rates["rqccuten"], frozen)
    rates["rthcuten"] = rates["rthcuten"] + frozen * FUSION / (CP * (np.float32(1.0) + np.float32(0.887) * qv)) / exner
    rates["rqccuten"] = rates["rqccuten"] + ice
