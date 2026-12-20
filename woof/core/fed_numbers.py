"""The number a scheme is owed for condensate handed to it as mass alone.

THE DEFECT.  P3 (mp 50 to 53) and ISHMAEL (mp 55) have no rule for a mass
that arrives with no number: their size limiters then put every particle at
the largest one they allow, 4.88e-5 kg (48.8 mg) for P3's unrimed ice,
4.6e-4 kg for ISHMAEL's, and rain at some 5 mm.  Two hands pass them such
mass, in WRF as here:

* a convection scheme returns an ice rate (``RQICUTEN``), a cloud-water
  rate (``RQCCUTEN``) and, for Kain-Fritsch, a rain rate, and no number
  beside any of them;
* a start or a boundary whose source publishes ice, rain or cloud water
  without their numbers leaves them at zero.

Measured on the 6 May 2024 Oklahoma storms in woof hex with P3 at 3 km,
where Grell-Freitas runs in every cell: after 30 minutes 83 percent of the
ice cells held particles over 10 mg (median 48 mg) and 25 to 30 dBZ echo
filled the map, where neither the radar, Thompson nor P3 without a
convection scheme had any.  Morrison and NSSL number the fed mass
themselves, and Thompson bounds its ice at 300 um, so none of them draws
that echo.

THE RULE.  Before the scheme runs, the mass the convection scheme fed this
step gets the number the engine's own cold starts give such a mass, on top
of the number already there, and a cell that holds a mass and no number at
all gets it for the whole mass.  Ice takes ``make_IceNumber`` (a size by
temperature, the one NOAA's physics gives convectively detrained ice), rain
``make_RainNumber`` and, in the packages that predict it, cloud water the
aerosol-free ``make_DropletNumber`` by surface
(:mod:`woof.core.thompson_entry`).  Ice and droplet numbers are
proportional to the mass at a given temperature or surface, so the steps of
a feed add up to the number of their sum.  Mass, rime, heat and vapour are
untouched.  Where a convection scheme returns a number of its own (CAM's),
that number is used and nothing is added.

THE SWITCH is correct-mode finding HN1 (:mod:`woof.correct_mode`, RunConfig
key ``hydrometeor_handover_numbers``): ``physics.mode = "exact"`` and a
strict WRF process keep the mass as WRF hands it.
"""
from __future__ import annotations

import numpy as np

from woof.core import constants as c

#: Scheme -> the numbers it is owed.  A scheme that numbers a fed mass
#: itself, or bounds it without drawing an echo of its own, has no row.
UNNUMBERED_MASS_SCHEMES: dict[int, tuple[str, ...]] = {
    50: ("ni", "nr"),
    51: ("ni", "nr", "nc"),
    52: ("ni", "nr", "nc"),
    53: ("ni", "nr", "nc"),
    55: ("ni", "nr"),
}

#: ``qsmall`` is P3's own floor (module_mp_p3.F): a mass below it goes back
#: to vapour, so it is owed no number.  ``nsmall``, P3's too, is no number.
_SOURCE = """
    const float qsmall = 1.0e-14f, nsmall = 1.0e-16f;
    float thermal = thp + thb;
    if (theta_m) thermal /= 1.0f + rvovrd * qv;
    const float temp = thermal * powf(p * inv_p0, rcp);
    const float rho = p / (rd * temp);

    // make_IceNumber: the mean diameter 3/lambda is twice the radiative
    // effective radius at this temperature, and N = q lambda^3 / (pi 890).
    int row = (int)(temp - 179.0f);
    row = row < 1 ? 1 : (row > 94 ? 94 : row);
    const float corr = temp - truncf(temp);
    const float reice = retab[row - 1] * (1.0f - corr) + retab[row] * corr;
    const float lam = 3.0f / (2.0e-6f * reice);
    const float ice_per_kg = lam * lam * lam * (float)(1.0 / (3.1415926536 * 890.0));
    if (qi >= qsmall) {
        if (!(ni > nsmall)) ni = qi * ice_per_kg;
        else if (fed_i > 0.0f) ni += min(fed_i * dt, qi) * ice_per_kg;
    }

    // make_RainNumber: exponential, N0 from 8e6 m-4 (0 C and above) to
    // 8e8 (-2 C and below); N = N0^(3/4) (q rho / (pi rho_w))^(1/4) / rho.
    if (qr >= qsmall) {
        const bool none = !(nr > nsmall);
        if (none || fed_r > 0.0f) {
            const float q = none ? qr : min(fed_r * dt, qr);
            const float n0 = 8.0f * powf(10.0f, min(max(279.15f - temp, 6.0f), 8.0f));
            nr = (none ? 0.0f : nr)
                + powf(n0, 0.75f)
                * powf(q * rho * (float)(1.0 / (3.1415926536 * 1000.0)), 0.25f) / rho;
        }
    }
"""

_DROPLETS = """
    const float qsmall = 1.0e-14f;
    if (qc >= qsmall) {
        const float per_kg = xland > 1.5f ? water_per_kg : land_per_kg;
        if (!(nc > 1.0e-16f)) nc = qc * per_kg;
        else if (fed_c > 0.0f) nc += min(fed_c * dt, qc) * per_kg;
    }
"""

_KERNELS: dict[str, object] = {}


def _kernel(name: str):
    """Built at first use, not at import: this module is imported where
    there is no card (the health census, the CPU test tier)."""
    kernel = _KERNELS.get(name)
    if kernel is None:
        import cupy as cp

        if name == "ice_rain":
            kernel = cp.ElementwiseKernel(
                "float32 thp, float32 thb, float32 qv, float32 p, float32 qi, "
                "float32 fed_i, float32 qr, float32 fed_r, raw float32 retab, "
                "float32 dt, float32 inv_p0, float32 rcp, float32 rd, "
                "float32 rvovrd, int32 theta_m",
                "float32 ni, float32 nr", _SOURCE, "gpuwm_fed_number_ice_rain")
        else:
            kernel = cp.ElementwiseKernel(
                "float32 qc, float32 fed_c, float32 xland, float32 land_per_kg, "
                "float32 water_per_kg, float32 dt",
                "float32 nc", _DROPLETS, "gpuwm_fed_number_droplets")
        _KERNELS[name] = kernel
    return kernel


def droplets_per_kg() -> tuple[np.float32, np.float32]:
    """``make_DropletNumber`` with no aerosol, per kg of cloud water: 11 um
    droplets over land, 17 um over water."""
    from woof.core.thompson_entry import make_droplet_number

    land, water = make_droplet_number(
        np.float32(1.0e-3), np.float32(0.0), np.array([1.0, 2.0], np.float32))
    return np.float32(land * np.float32(1.0e3)), np.float32(water * np.float32(1.0e3))


def fed_rates(state, number: str, mass_rate: str):
    """The rate (kg/kg/s) at which convection feeds this step's mass, or zero.

    Zero where the scheme hands a number of its own beside the mass (CAM's
    deep and shallow convection name it in ``extra_scalars``), and before
    the first convection call.
    """
    driver = getattr(state, "physics", None)
    rates = getattr(driver, "cu_rates", None)
    tendencies = getattr(driver, "cumulus_tendencies", None)
    if number in (getattr(tendencies, "extra_scalars", None) or {}):
        return np.float32(0.0)
    rate = None if rates is None else rates.get(mass_rate)
    if rate is None:
        return np.float32(0.0)
    own = getattr(state, number)
    if rate.shape != own.shape:
        raise ValueError(
            f"the convection rate {mass_rate} {rate.shape} does not cover the "
            f"number {number} {own.shape}; numbering it would number the "
            "wrong cells")
    return rate


def number_unnumbered_mass(state, cfg, dt: float) -> bool:
    """Number the mass the scheme is about to size; True where the rule ran."""
    from woof.ingest.handover_numbers import closure_active

    owed = UNNUMBERED_MASS_SCHEMES.get(int(getattr(cfg, "mp_physics", 0) or 0))
    if owed is None or not closure_active(cfg):
        return False
    # A packed ensemble hands (level, member, y, x) views and a shared base.
    thb = state.thb if state.thb.ndim > 1 else state.thb[:, None, None]
    fed = {name: fed_rates(state, name, rate) for name, rate in (
        ("ni", "rqicuten"), ("nr", "rqrcuten"), ("nc", "rqccuten"))
        if name in owed}
    fields = getattr(getattr(state, "physics", None), "fields", None) or {}
    xland = fields.get("xland")
    xland = np.float32(1.0) if xland is None else xland
    if not hasattr(state.ni, "get"):
        _number_on_host(state, thb, fed, xland, np.float32(dt),
                        predict_nc="nc" in owed)
        return True
    import cupy as cp

    from woof.core.thompson_entry import ICE_RETAB

    _kernel("ice_rain")(
        state.thp, thb, state.qv, state.p, state.qi, fed["ni"],
        state.qr, fed["nr"], cp.asarray(ICE_RETAB, dtype=cp.float32),
        np.float32(dt), np.float32(1.0 / c.P0), np.float32(c.RCP),
        np.float32(c.RD), np.float32(c.RVOVRD),
        np.int32(bool(getattr(state, "use_theta_m", 0))), state.ni, state.nr)
    if "nc" in owed:
        land, water = droplets_per_kg()
        _kernel("droplets")(state.qc, fed["nc"], xland, land, water,
                            np.float32(dt), state.nc)
    return True


def _number_on_host(state, thb, fed, xland, dt, *, predict_nc) -> None:
    """The same rule for a state held in host arrays (the CPU reference)."""
    from woof.core.thompson_entry import (make_droplet_number, make_ice_number,
                                           make_rain_number)

    thermal = state.thp + thb
    if getattr(state, "use_theta_m", 0):
        thermal = thermal / (np.float32(1.0) + np.float32(c.RVOVRD) * state.qv)
    temp = (thermal * (state.p * np.float32(1.0 / c.P0))
            ** np.float32(c.RCP)).astype(np.float32)
    rho = (state.p / (np.float32(c.RD) * temp)).astype(np.float32)
    relations = {
        "ni": ("qi", lambda q: make_ice_number(q * rho, temp)),
        "nr": ("qr", lambda q: make_rain_number(q * rho, temp)),
    }
    if predict_nc:
        relations["nc"] = ("qc", lambda q: make_droplet_number(
            q * rho, np.float32(0.0), np.broadcast_to(xland, q.shape)))
    for name, (mass_name, relation) in relations.items():
        mass, number = getattr(state, mass_name), getattr(state, name)
        active = mass >= np.float32(1.0e-14)
        none = active & ~(number > np.float32(1.0e-16))
        step = np.minimum(np.maximum(fed[name] * dt, np.float32(0.0)), mass)
        owed = np.where(none, mass, np.where(active, step, np.float32(0.0)))
        owed = np.broadcast_to(owed, mass.shape).astype(np.float32)
        # The rain relation takes a logarithm, so it sees owed cells alone.
        safe = np.where(owed > 0, owed, np.float32(1.0))
        added = np.where(owed > 0, relation(safe) / rho, np.float32(0.0))
        number[...] = np.where(none, added, number + added).astype(np.float32)
