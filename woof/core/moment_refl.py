"""10 cm reflectivity from the sizes a scheme carries.

Four schemes have no radar code in WRF, or code this engine does not carry,
and their runs wrote no REFL_10CM: every radar map of a run with one of them
was missing.  Their particle sizes are known, and 10 cm radar scattering from
rain, snow and graupel is Rayleigh: the sum of the sixth power of the melted
diameters.  Ice returns 0.224 of what water of the same melted size returns
(Smith 1984, JCAM 23, 1258-1260), and melting ice, above 0 C, returns as water.

- 11, CAM 5.1: exponential rain and snow from the scheme's mass and number.
- 30, fast spectral bin: the 33 bins of water, of snow and of graupel or hail,
  summed.  Before its first step the scheme has no bins, and its bulk start
  (woof/core/fast_sbm_bulk_start.py) gives the exponential slopes used here.
- 95, Eta Ferrier: rain and ice at the mean sizes its column code gives them.
- 96, MAD-WRF: the snow it transports, at WRF's single-moment snow slope.
"""
import numpy as np

SCHEMES = {11: "CAM 5.1", 30: "FAST_SBM", 95: "Eta Ferrier", 96: "MAD-WRF"}
ICE_FACTOR = 0.224
FLOOR_DBZ = -35.0
T0 = 273.15
#: (6 / (pi 1000 kg m-3))^2, m6 to mm6: the melted diameter^6 of a particle per mass^2.
MELTED6 = (6.0 / (np.pi * 1000.0)) ** 2 * 1.0e18
BINS = 33


def _exponential(cp, water, number):
    """mm6 m-3 of an exponential distribution of ``water`` kg m-3 in ``number`` m-3."""
    # Its mean squared particle mass is 20 times the mean mass squared.
    return cp.where((water > 1e-12) & (number > 0), 20 * MELTED6 * water * (water / cp.maximum(number, 1e-6)), 0)


def _sloped(cp, water, intercept, density):
    """The number (m-3) of an exponential distribution of that intercept (m-4)."""
    return intercept ** .75 * (cp.maximum(water, 0) / (np.pi * density)) ** .25


def _eta_ice_number(cp, ice, rime, celsius, massi):
    """Eta Ferrier's large-ice number: mean size by temperature, held to 1 to 5 per litre."""
    size = cp.clip(1000 * cp.exp(.0536 * celsius), 50, 1000).astype(cp.int32)
    per_size = ice / cp.maximum(rime, 1)
    return cp.minimum(cp.clip(per_size / massi[size - 50], 1e3, 5e3), per_size / massi[0])


def _level(cp, mp, k, field, rho, celsius, massi, weights):
    """(water, ice) reflectivity of level ``k``, mm6 m-3."""
    def content(name):
        value = field(name)
        return 0 * rho if value is None else cp.maximum(value[k], 0) * rho
    rain, snow = content("qr"), content("qs")
    if mp == 11:
        rain_number, snow_number = content("nr"), content("ns")
        return (_exponential(cp, rain, cp.where(rain_number > 0, rain_number, _sloped(cp, rain, 8e6, 1000))),
                _exponential(cp, snow, cp.where(snow_number > 0, snow_number, _sloped(cp, snow, 3e6, 250))))
    if mp == 95:
        # Rain keeps the 8e6 m-4 slope inside mean sizes of 50 to 1000 um.
        mean = cp.clip((rain / (np.pi * 1000 * 8e6)) ** .25, 50e-6, 1e-3)
        return (_exponential(cp, rain, rain / (np.pi * 1000 * mean ** 3)),
                _exponential(cp, snow, _eta_ice_number(cp, snow, field("f_rimef_phy")[k], celsius, massi)))
    if mp == 96:
        intercept = cp.minimum(2e6 * cp.exp(.12 * cp.maximum(-celsius, 0)), 1e11)
        return (_exponential(cp, rain, _sloped(cp, rain, 8e6, 1000)),
                _exponential(cp, snow, _sloped(cp, snow, intercept, 100)))
    if weights is not None:
        bins = field("fast_sbm_bins")
        # Not a matrix product: that would load cuBLAS, which an install need not have.
        water, snow, graupel = (cp.maximum((weights * bins[i:i + BINS, k]).sum(0), 0) * rho
                                for i in (0, BINS, 2 * BINS))
        return water, snow + graupel
    graupel = content("qg")
    return (_exponential(cp, rain, _sloped(cp, rain, 8e6, 1000)),
            _exponential(cp, snow, _sloped(cp, snow, 3e6, 1000))
            + _exponential(cp, graupel, _sloped(cp, graupel, 4e6, 1000)))


def reflectivity(state, cfg):
    """Fill and return the state's ``refl_10cm`` (dBZ) from its present fields.

    Under strict numerics the field is WRF's: WRF's microphysics driver hands
    CAMMGMPSCHEME, ETAMPNEW, MADWRF_MP and FAST_KHAIN_LYNN_SHPUND no REFL_10CM
    (module_microphysics_driver.F), so it keeps its initial zeros.
    """
    from woof.numerics import strict_promised
    if strict_promised():
        refl = state.scratch(tuple(state.p.shape), "refl_10cm")
        refl.fill(0)
        return refl
    import cupy as cp
    from woof.core import constants as c
    mp = int(cfg.mp_physics)
    refl = state.scratch(tuple(state.p.shape), "refl_10cm")
    massi = weights = None
    if mp == 95:
        from woof.core.etanew_tables import load_tables
        massi = cp.asarray(load_tables().flat[9 * 951:10 * 951], dtype=cp.float32)
    bins = getattr(state, "fast_sbm_bins", None)
    if mp == 30 and bins is not None and bool(cp.any(bins[:3 * BINS])):
        from woof.core.fast_sbm_bulk_start import mass_grid_kg
        weights = cp.asarray(MELTED6 * mass_grid_kg(), dtype=cp.float32)[:, None, None]
    field = lambda name: getattr(state, name, None)
    theta = state.total_theta() if getattr(state, "use_theta_m", 0) else None
    # One level at a time: this runs on output steps, beside a full card.
    for k in range(refl.shape[0]):
        warm = theta[k] if theta is not None else state.thb[k] + state.thp[k]
        celsius = warm * cp.power(state.p[k] / np.float32(c.P0), np.float32(c.RCP)) - np.float32(T0)
        water, ice = _level(cp, mp, k, field, 1 / state.alt[k], celsius, massi, weights)
        total = water + ice * cp.where(celsius < 0, np.float32(ICE_FACTOR), np.float32(1))
        refl[k] = 10 * cp.log10(cp.maximum(total, 10 ** (FLOOR_DBZ / 10)))
    return refl


def stash(state, cfg):
    """Hand the frame's reflectivity to the history writer."""
    from woof.core.physics_inventory import WRF_INACTIVE_REFL_MICROPHYSICS
    from woof.core.refl import stash_refl_10cm
    from woof.wrf_exact import ENABLED
    if ENABLED and cfg.mp_physics in WRF_INACTIVE_REFL_MICROPHYSICS:
        refl = state.scratch(tuple(state.p.shape), "refl_10cm")
        refl.fill(0)
    else:
        refl = reflectivity(state, cfg)
    stash_refl_10cm(state, refl)
