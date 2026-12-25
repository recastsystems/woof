"""Number concentrations for hydrometeor mass handed from one model to another.

THE BREAKAGE.  Every route that starts a child from another model's state
(``prep --source hex-global`` and the nest add-ons that feed it, ``woof
downscale``, any analysis carrying condensate) can hand the child a
hydrometeor MASS whose NUMBER concentration is zero: the parent published no
number (a single-moment parent such as hex's WSM6), the child's scheme
carries a moment the parent's does not, or an interpolation clamp zeroed the
number beside a positive mass.  A two-moment scheme handed ``q > 0, N = 0``
sizes the mass at its slope limit.  Morrison (mp=10) then holds 2.8 mm rain,
2 mm snow and graupel and 350 um ice (module_mp_morr_two_moment.F
lammin bounds, morrison.cu ``morr_bound_one``); WRF's real.exe leaves exactly
those zeros for Morrison (it seeds numbers for Thompson only,
module_initialize_real.F:4829-4852).  Measured on the init-from-any-run
proof (GFS 2024-05-06 12Z, hex 15 km -> ArWen 3 km -> ArWen 1 km): the 3 km
child's first map was empty (341,746 NaN reflectivity values), every hourly
boundary update brought 469-518 such columns into its outer rows (40-55 dBZ
edge bands), and the 1 km child started with 60-70 dBZ rings, 151 dBZ peaks
and 32 m/s updrafts 15 minutes in where its parent had 4 m/s.

WHAT THIS DOES.  Where a child scheme's number is at or below zero and its
paired mass is above the scheme's activity floor, the number is diagnosed
from the mass with relations of that scheme's family; a number the state
already holds above zero (one carried from the parent) is kept.  Thompson
(mp 8 and 28) and RCON (mp 29) keep their own real.exe seeding, already exact in
:mod:`woof.ingest.real` for the analysed-state routes; this module applies
the same make_RainNumber / make_IceNumber / make_DropletNumber
(:mod:`woof.core.thompson_entry`) on the routes that do not pass through
that initializer (``woof downscale``).  TEMPO (mp 900), Thompson's
successor, carries the same three numbers under the same bounds and takes
the same seeding, start and ring, under this module's switch: real.exe seeds
it nothing.  So does Thompson graupel-hail (mp 38).  The graupel number and
volume of both are closed too, each by its own scheme's relation
(:func:`graupel_moments`).  Morrison has no mass-to-number
relation of its own, so its closure is written here, from the distributions
the scheme itself assumes (inverse-exponential, mu = 0, the scheme's own
densities and lambda bounds):

* rain: Thompson's make_RainNumber (an exponential with the Marshall-Palmer
  intercept 8e6 m^-4 above 0 C, 8e8 at or below -2 C, which is the
  distribution family Morrison's rain carries), then Morrison's
  [lamminr, lammaxr] bound;
* cloud ice: the Cooper (1986) curve Morrison nucleates ice with
  (morrison.cu INUC = 0: 0.005 exp(0.304 (273.15 - T)) per litre, at most
  500 per litre), then Morrison's [lammini, lammaxi] bound;
* snow: an exponential with the Gunn-Marshall intercept 3e6 m^-4, then
  [lammins, lammaxs];
* graupel: an exponential with Lin et al. (1983)'s intercept, 4e6 m^-4 for
  graupel (morr_rimed_ice = 0, 400 kg m^-3) and 4e4 m^-4 for hail
  (morr_rimed_ice = 1, 900 kg m^-3), then [lamming, lammaxg];
* cloud droplets: Morrison's droplet number is not transported; the scheme
  writes NDCNST = 250 per cm^3 over every cell it runs on, every call
  (morrison.cu ``nc3d = NDCNST*1e6/rho``).  A handed-over Morrison state
  starts with exactly that value everywhere, so the first frame and any
  cell the scheme does not visit carry the number the scheme would.  With
  prescribed aerosol (mp=40) it is transported, so it starts at that value
  where there is cloud water and at zero elsewhere, which is what the
  scheme leaves in clear air.

THE SWITCH.  The closure is correct-mode finding HN1
(:mod:`woof.correct_mode`), RunConfig key ``hydrometeor_handover_numbers``.
``physics.mode = "exact"`` authors the key False, and so does a strict WRF
process (``GPUWM_WRF_EXACT=1``, which also refuses it True): those keep
real.exe's zeros and WRF's tendency-only scalar ring, byte-identical to the
code before this module existed.  Every gate reads the run's configuration
(:func:`closure_active`), never the process alone: a ``physics.mode =
"exact"`` run without the environment variable once still got the closure.
"""
from __future__ import annotations

from typing import Mapping, MutableMapping

import numpy as np

#: Morrison's own constants (morrison_constants.cuh, the
#: module_mp_morr_two_moment.F MORR_TWO_MOMENT_INIT values).
MORRISON_RHOW = 997.0
MORRISON_RHOI = 500.0
MORRISON_RHOSN = 100.0
MORRISON_RHOG = {0: 400.0, 1: 900.0}
MORRISON_NDCNST_PER_CM3 = 250.0
MORRISON_LAMBDA_BOUNDS = {
    # (lammin, lammax) in m^-1
    "rain": (1.0 / 2800.0e-6, 1.0 / 20.0e-6),
    "ice": (1.0 / (2.0 * 125.0e-6 + 100.0e-6), 1.0 / 1.0e-6),
    "snow": (1.0 / 2000.0e-6, 1.0 / 10.0e-6),
    "graupel": (1.0 / 2000.0e-6, 1.0 / 20.0e-6),
}
#: Exponential intercepts (m^-4) for the species Morrison sizes from a fixed
#: intercept here (rain takes make_RainNumber's temperature ramp instead).
MORRISON_SNOW_N0 = 3.0e6
MORRISON_GRAUPEL_N0 = {0: 4.0e6, 1: 4.0e4}
#: Cooper (1986) as Morrison evaluates it, per m^3, and its cap.
COOPER_COEFF_PER_M3 = 0.005 * 1000.0
COOPER_SLOPE = 0.304
COOPER_CAP_PER_M3 = 500.0e3

#: (mass, number) pairs a handed-over state closes, per child scheme.  The
#: Thompson rows are real.exe's own (woof.boundary_fields
#: COLD_START_SEEDED_NUMBERS); the Morrison row is this module's closure.
MORRISON_HANDOVER_NUMBERS = (("qr", "nr"), ("qi", "ni"), ("qs", "ns"), ("qg", "ng"))
#: The schemes that take it.  Morrison with prescribed aerosol (mp=40) is
#: mp=10's process code under the same distributions and bounds.  Its droplet
#: number is a transported scalar, so it is seeded with its mass and rides the
#: ring like the other four, at the NDCNST the scheme itself holds
#: (module_mp_morr_two_moment_aero.F:1799; aercu_opt=2 then predicts it).
#: CAM 5.1 Morrison-Gettelman (mp=11) carries the same moments without graupel
#: and sizes a mass at N = 0 at its own slope limit, a 50 um droplet: from a
#: 3 km GFS start (20250519 18Z) its cloud water drizzled out at once, over
#: 20 dBZ on 24 % of the area after 5 min against 4 % under mp=10, and 4 %
#: with this row.
MORRISON_FAMILY_NUMBERS = {
    10: MORRISON_HANDOVER_NUMBERS,
    11: (("qc", "nc"), ("qr", "nr"), ("qi", "ni"), ("qs", "ns")),
    40: (("qc", "nc"), *MORRISON_HANDOVER_NUMBERS),
}
_SPECIES_KIND = {"qc": "cloud", "qr": "rain", "qi": "ice", "qs": "snow", "qg": "graupel"}

#: The number moment that sizes each hydrometeor mass, where a scheme
#: carries one (the ring forces a number back together with its mass).
PAIRED_NUMBER_OF_MASS = {"qc": "nc", "qr": "nr", "qi": "ni", "qs": "ns", "qg": "ng"}


#: The RunConfig key of correct-mode finding HN1 (woof/correct_mode.py).
HANDOVER_NUMBERS_KEY = "hydrometeor_handover_numbers"


#: What a scheme takes graupel to be where its host carries neither a number
#: nor a volume: ``(density in kg m^-3, log10 of the intercept in m^-4 at
#: 1e-8 kg m^-3)``, from the scheme's own branch for such a host.
#:
#: * 900: TEMPO, module_mp_tempo_main.F90 graupel_check_and_update and
#:   module_mp_tempo_params.F90:27.
#: * 38: WRF v4.6.1 module_mp_thompson.F:1267-1277, the driver's branch that is
#:   not hail aware; its density is rho_g(idx_bg1), :78-79.
GRAUPEL_RELATIONS = {38: (400.0, 3.0), 900: (500.0, 3.4)}
#: The intercept's bounds (gonv_min and gonv_max), the same in both.
GRAUPEL_INTERCEPT_BOUNDS = (1.0e2, 1.0e6)


def graupel_moments(mp_physics: int, mass, rho):
    """``(number, volume)`` per kg (m^3 per kg) of a graupel mass that has none.

    The relation the scheme itself uses for a host that carries no graupel
    number (:data:`GRAUPEL_RELATIONS`): an exponential whose intercept is
    10**(a + 2/7 (log10(q rho) + 8)), at one density.  It is the relation of
    single-moment Thompson graupel, which is what HRRR's graupel is, so a
    start from HRRR keeps graupel that is small where there is a trace of it
    and large in a storm: median volume 0.8 mm at 1e-8 kg m^-3 and 2.8 mm at
    1e-5 for TEMPO; 1.1 mm, 3.8 mm, and 8.6 mm at 1e-3 for graupel-hail.
    """
    density, at_1e8 = GRAUPEL_RELATIONS[int(mp_physics)]
    xp = _xp(mass)
    q = xp.asarray(mass, dtype=xp.float64)
    rho64 = xp.asarray(rho, dtype=xp.float64)
    per_m3 = q * rho64
    intercept = xp.clip(
        10.0 ** (at_1e8 + 2.0 / 7.0 * (xp.log10(xp.maximum(per_m3, 1.0e-9)) + 8.0)),
        *GRAUPEL_INTERCEPT_BOUNDS)
    am = np.pi * density / 6.0
    # N = N0/lambda with q rho = am N0 Gamma(4) / lambda^4 (mu = 0, bm = 3).
    number = intercept * (per_m3 / (6.0 * am * intercept)) ** 0.25 / rho64
    floor = 1.1754944e-38          # the smallest normal FP32, never a zero
    return (xp.maximum(number, floor).astype(xp.float32),
            xp.maximum(q / density, floor).astype(xp.float32))


def closure_active(cfg) -> bool:
    """Whether ``cfg`` (a RunConfig, a mapping, or None) runs the closure.

    Its ``hydrometeor_handover_numbers`` key decides, as every correct-mode
    key does: ``physics.mode = "exact"`` sets it False.  A configuration that
    does not name the key (None, or an object without it) reads the RunConfig
    default, :data:`woof.correct_mode.CORRECT_KEYS_DEFAULT`.  Always False in
    a strict WRF process, which keeps real.exe's zeros.
    """
    from woof import correct_mode
    if correct_mode.STRICT:
        return False
    default = correct_mode.CORRECT_KEYS_DEFAULT
    if cfg is None:
        value = default
    elif isinstance(cfg, Mapping):
        value = cfg.get(HANDOVER_NUMBERS_KEY, default)
    else:
        value = getattr(cfg, HANDOVER_NUMBERS_KEY, default)
    return value is True


def _closure_pairs(mp: int) -> tuple[tuple[str, str], ...]:
    if mp in MORRISON_FAMILY_NUMBERS:
        return MORRISON_FAMILY_NUMBERS[mp]
    from woof.boundary_fields import (
        COLD_START_SEEDED_NUMBERS, HANDOVER_GRAUPEL_MOMENTS,
        HANDOVER_SEEDED_NUMBERS)
    return (*COLD_START_SEEDED_NUMBERS.get(
        mp, HANDOVER_SEEDED_NUMBERS.get(mp, ())),
        *(("qg", name) for name in HANDOVER_GRAUPEL_MOMENTS.get(mp, ())[:1]))


def handover_number_pairs(mp_physics: int, cfg) -> tuple[tuple[str, str], ...]:
    """The (mass, number) pairs a child of ``mp_physics`` under ``cfg`` seeds.

    Thompson's rows are real.exe's own seeds and hold in every mode; the
    Morrison, TEMPO and graupel-hail rows are this module's closure and only
    where it is on.
    """
    mp = int(mp_physics)
    from woof.boundary_fields import (
        COLD_START_SEEDED_NUMBERS, HANDOVER_SEEDED_NUMBERS,
        cold_start_number_pairs, handover_graupel_moments)
    if mp not in COLD_START_SEEDED_NUMBERS and not closure_active(cfg):
        return ()
    if mp in HANDOVER_SEEDED_NUMBERS and int(
            getattr(cfg, "mp_physics", 0) or 0) == mp:
        return (*cold_start_number_pairs(cfg),
                *(("qg", name) for name in handover_graupel_moments(cfg)[:1]))
    return _closure_pairs(mp)


def _xp(value):
    try:
        import cupy
        return cupy.get_array_module(value)
    except Exception:  # cupy absent: host only
        return np


def morrison_droplet_number(rho, xp=None):
    """Morrison's diagnostic droplet number, per kg, at density ``rho``."""
    xp = xp or _xp(rho)
    return (xp.float32(MORRISON_NDCNST_PER_CM3 * 1.0e6)
            / xp.asarray(rho, dtype=xp.float32)).astype(xp.float32)


def _bounded_number(xp, mass_per_m3, number_per_m3, density, kind):
    """Morrison's own lambda limiter on an inverse-exponential (mu = 0)."""
    lammin, lammax = MORRISON_LAMBDA_BOUNDS[kind]
    c = np.pi * density
    lam = xp.cbrt(c * number_per_m3 / mass_per_m3)
    lam = xp.clip(lam, lammin, lammax)
    return lam * lam * lam * mass_per_m3 / c


def morrison_least_number(kind: str, mass, *, rimed: int = 1):
    """The number (per kg) at which ``mass`` (kg/kg) sits on Morrison's lammin."""
    density = {"rain": MORRISON_RHOW, "ice": MORRISON_RHOI,
               "snow": MORRISON_RHOSN,
               "graupel": MORRISON_RHOG[int(rimed)]}[kind]
    lammin = MORRISON_LAMBDA_BOUNDS[kind][0]
    return lammin ** 3 * mass / (np.pi * density)


def morrison_number_per_kg(kind: str, mass, rho, temperature, *, rimed: int = 1):
    """Diagnosed Morrison number (per kg) for ``mass`` (kg/kg) of ``kind``."""
    xp = _xp(mass)
    q = xp.asarray(mass, dtype=xp.float64)
    rho64 = xp.asarray(rho, dtype=xp.float64)
    mass_m3 = q * rho64
    if kind == "rain":
        from woof.core.thompson_entry import make_rain_number
        host_mass = mass_m3.get() if xp is not np else mass_m3
        host_t = (xp.asarray(temperature).get() if xp is not np
                  else np.asarray(temperature))
        number = xp.asarray(make_rain_number(host_mass, host_t), dtype=xp.float64)
        number = _bounded_number(xp, mass_m3, number, MORRISON_RHOW, "rain")
    elif kind == "ice":
        t = xp.asarray(temperature, dtype=xp.float64)
        number = xp.minimum(COOPER_COEFF_PER_M3 * xp.exp(COOPER_SLOPE * (273.15 - t)),
                            COOPER_CAP_PER_M3)
        number = _bounded_number(xp, mass_m3, number, MORRISON_RHOI, "ice")
    elif kind in ("snow", "graupel"):
        density = MORRISON_RHOSN if kind == "snow" else MORRISON_RHOG[int(rimed)]
        n0 = MORRISON_SNOW_N0 if kind == "snow" else MORRISON_GRAUPEL_N0[int(rimed)]
        lam = (np.pi * density * n0 / mass_m3) ** 0.25
        number = _bounded_number(xp, mass_m3, n0 / lam, density, kind)
    elif kind == "cloud":
        number = xp.full_like(mass_m3, MORRISON_NDCNST_PER_CM3 * 1.0e6)
    else:
        raise ValueError(f"no Morrison number relation for {kind!r}")
    # A vanishing mass keeps a representable positive number (the smallest
    # normal FP32) rather than rounding to the zero this closure removes.
    return xp.maximum(number / rho64, 1.1754944e-38).astype(xp.float32)


def _thompson_number_per_kg(kind, mass, rho, temperature, *, nwfa=None, xland=None):
    from woof.core.thompson_entry import (make_droplet_number, make_ice_number,
                                           make_rain_number)
    q = np.asarray(mass, dtype=np.float32)
    r = np.asarray(rho, dtype=np.float32)
    mass_m3 = (q * r).astype(np.float32)
    if kind == "rain":
        number = make_rain_number(mass_m3, temperature)
    elif kind == "ice":
        number = make_ice_number(mass_m3, temperature)
    elif kind == "cloud":
        aerosol = (np.zeros_like(mass_m3) if nwfa is None
                   else (np.asarray(nwfa, dtype=np.float32) * r).astype(np.float32))
        land = np.ones_like(mass_m3) if xland is None else np.asarray(xland, dtype=np.float32)
        number = make_droplet_number(mass_m3, aerosol, land)
    else:
        raise ValueError(f"no Thompson number relation for {kind!r}")
    return (np.asarray(number, dtype=np.float32) / r).astype(np.float32)


def take(array, idx, shape):
    """``array`` (broadcast to ``shape``) at index tuple ``idx``, on idx's side.

    Host arrays indexed by device indices (or the reverse) are moved to the
    index's side first, element by element only for the seeded cells.
    """
    ixp = _xp(idx[0])
    axp = _xp(array)
    if axp is not ixp:
        if ixp is np:          # device array, host index
            array = axp.asnumpy(axp.broadcast_to(array, shape)[tuple(axp.asarray(i) for i in idx)])
            return array
        host_idx = tuple(i.get() for i in idx)   # host array, device index
        return ixp.asarray(np.broadcast_to(np.asarray(array), shape)[host_idx])
    return axp.broadcast_to(axp.asarray(array), shape)[idx]


def close_numbers(mp_physics: int, masses: Mapping[str, object],
                  numbers: MutableMapping[str, object], *, rho, temperature,
                  rimed: int = 1, nwfa=None, xland=None,
                  bound_thompson: bool = False) -> dict | None:
    """Fill ``numbers`` in place where the paired mass has no number.

    ``bound_thompson`` also applies Thompson's entry clamps to numbers the
    child already holds (:func:`_bound_thompson_numbers`); the offline
    child asks for it, because its numbers are carried across a scheme edge.

    ``numbers`` may also hold the scheme's graupel volume (TEMPO's ``volg``,
    graupel-hail's ``qvolg``), closed with its number.  ``masses`` and
    ``numbers`` map state names to same-shaped uncoupled arrays (per kg);
    ``rho`` (kg m^-3) and ``temperature`` (K) match them.
    Only cells with mass above the activity floor and a number at or below
    zero are written.  Returns a receipt, or None when the scheme closes
    nothing here (no pairs, or a strict process).  The caller gates on the
    run's configuration (:func:`closure_active`).
    """
    from woof import correct_mode
    mp = int(mp_physics)
    pairs = _closure_pairs(mp)
    if not pairs or correct_mode.STRICT:
        return None
    # rho and temperature may be callables taking the seeded cells' index
    # tuple and returning their values there, so only the seeded cells'
    # density and temperature are ever formed.
    def at(value, idx, shape):
        if callable(value):
            return value(idx)
        return take(value, idx, shape)

    morrison = mp in MORRISON_FAMILY_NUMBERS
    receipt = {"mp_physics": mp, "species": {}, "cells_total": 0,
               "policy": ("morrison-handover-closure-v1" if morrison
                          else "thompson-real-exe-seed")}
    for mass_name, number_name in pairs:
        if mass_name not in masses or number_name not in numbers:
            continue
        q = masses[mass_name]
        n = numbers[number_name]
        xp = _xp(n)
        # Any mass above zero, as real.exe's Thompson seed reads it: a
        # number left at zero beside a positive mass is the defect itself.
        seed = (xp.asarray(q) > 0) & (xp.asarray(n) <= 0)
        if morrison and _SPECIES_KIND[mass_name] in MORRISON_LAMBDA_BOUNDS:
            # So is a number far below the least Morrison's own limiter
            # allows its mass (lambda under lammin): an interpolation that
            # carried the mass and rounded the number to ~0 (measured: rain
            # 6.4e-8 kg/kg beside 2.6e-16 per kg, a 151 dBZ first-frame
            # cell).  Half the limiter's number, so a parent cell the scheme
            # itself left at its bound is kept.
            seed |= (xp.asarray(q) > 0) & (
                xp.asarray(n) < 0.5 * morrison_least_number(_SPECIES_KIND[mass_name],
                                                            xp.asarray(q), rimed=rimed))
        count = int(seed.sum())
        receipt["species"][number_name] = count
        receipt[f"{_SPECIES_KIND[mass_name]}_number_seed"] = {"seeded_cells": count}
        receipt["cells_total"] += count
        if not count:
            continue
        idx = xp.nonzero(seed)
        qs = xp.asarray(q)[idx]
        rs = xp.asarray(at(rho, idx, seed.shape))
        ts = xp.asarray(at(temperature, idx, seed.shape))
        kind = _SPECIES_KIND[mass_name]
        if morrison:
            value = morrison_number_per_kg(kind, qs, rs, ts, rimed=rimed)
        elif kind == "graupel":
            value, _ = graupel_moments(mp, qs, rs)
        else:
            host = (lambda a: a.get() if xp is not np else np.asarray(a))
            aero = None if nwfa is None else host(take(nwfa, idx, seed.shape))
            # A 2-D land mask broadcasts over the levels.
            land = None if xland is None else host(take(xland, idx, seed.shape))
            value = xp.asarray(_thompson_number_per_kg(
                kind, host(qs), host(rs), host(ts), nwfa=aero, xland=land))
        bad = ~xp.isfinite(value) | (value <= 0)
        if bool(bad.any()):
            # A trace mass at or below Thompson's activity floor R1 (a parent
            # frame's 1e-45 kg/kg rain beside a zero count) overflows the
            # size relation to NaN.  The scheme treats such a cell as holding
            # none of the species, so its number is left as handed; a broken
            # moment above the floor still refuses the child.
            from woof.core.thompson_entry import R1
            if bool((bad & (qs > R1)).any()):
                raise FloatingPointError(
                    f"the {number_name} closure produced a non-finite or non-positive "
                    f"number in {count} seeded cell(s); refusing rather than handing "
                    "the child a broken moment")
            keep = ~bad
            trace = int(bad.sum())
            receipt["species"][number_name] = count - trace
            receipt[f"{kind}_number_seed"] = {"seeded_cells": count - trace,
                                              "trace_cells_left": trace}
            receipt["cells_total"] -= trace
            idx = tuple(i[keep] for i in idx)
            value = value[keep]
        n[idx] = value.astype(n.dtype)
    from woof.boundary_fields import graupel_volume_field
    volume_name = graupel_volume_field(mp)
    if volume_name in numbers and "qg" in masses:
        # Graupel volume, wherever its mass has none.
        q, volume = masses["qg"], numbers[volume_name]
        xp = _xp(volume)
        idx = xp.nonzero((xp.asarray(q) > 0) & (xp.asarray(volume) <= 0))
        receipt["graupel_volume_seed"] = {"seeded_cells": int(idx[0].size)}
        if idx[0].size:
            _, value = graupel_moments(mp, xp.asarray(q)[idx], 1.0)
            volume[idx] = value.astype(volume.dtype)
    if mp in (8, 28, 29, 38, 900) and bound_thompson:
        # TEMPO's rain and ice checks are the same bounds (tempo_column.cuh
        # rain_check_and_update, ice_check_and_update), and graupel-hail and
        # RCON (module_mp_rcon.F:1895-1948) run the very block.
        _bound_thompson_numbers(masses, numbers, rho=rho, at=at,
                                receipt=receipt)
    return receipt


def _bound_thompson_numbers(masses, numbers, *, rho, at, receipt) -> None:
    """Thompson's own entry clamps on numbers a child was handed.

    THE BREAKAGE THIS PREVENTS (CP-CHILD-PHYSICS-2026-10-24): a Thompson
    child of a Morrison parent carries the parent's rain number, and where
    Morrison holds a trace of rain with almost no drops (7e-8 kg/kg beside
    1e-6 per kg) the child's analysis frame drew 50-66 dBZ points the
    parent's own map does not have.  Thompson bounds the rain median volume
    diameter to [0.75 D0r, 2.5 mm] and cloud ice to [5, 300] um at its first
    call (module_mp_thompson.F:1853-1898, ported in
    :mod:`woof.core.thompson_entry`); a handed-over number outside those
    bounds is set to the bound here, so the frames written before the first
    step show the state the scheme runs.  Numbers already inside are left
    bit for bit.
    """
    from woof.core.thompson_entry import R1, np_thompson_entry_numbers

    for mass_name, number_name, species in (("qr", "nr", "rain"),
                                            ("qi", "ni", "ice")):
        if mass_name not in masses or number_name not in numbers:
            continue
        n = numbers[number_name]
        xp = _xp(n)
        q = xp.asarray(masses[mass_name])
        live = (q > R1) & (xp.asarray(n) > 0)
        if not bool(live.any()):
            continue
        idx = xp.nonzero(live)
        host = (lambda a: a.get() if xp is not np else np.asarray(a))
        q_live = host(q[idx])
        n_live = host(xp.asarray(n)[idx])
        rho_live = host(xp.asarray(at(rho, idx, live.shape)))
        bounded = np_thompson_entry_numbers(species, q_live, n_live, rho_live)
        moved = np.abs(bounded - n_live) > 1.0e-3 * np.maximum(n_live, 1.0e-30)
        count = int(moved.sum())
        receipt[f"{species}_number_bounded"] = {"cells": count}
        if not count:
            continue
        cells = tuple(xp.asarray(np.asarray(host(i))[moved]) for i in idx)
        n[cells] = xp.asarray(bounded[moved]).astype(n.dtype)


def _thompson_least_number(species: str) -> float:
    """The number per kg of mass at which Thompson's entry block holds its largest particle.

    2.5 mm median volume diameter for rain, 300 um for cloud ice, 100 um for droplets.  Read off the entry block
    itself (:func:`woof.core.thompson_entry.np_thompson_entry_numbers`) at a mass whose ten particles per m^3 are
    far too large; the ratio does not depend on the mass or the density.
    """
    from woof.core.thompson_entry import np_thompson_entry_numbers
    return float(np_thompson_entry_numbers(species, 1.0e-4, 10.0, 1.0)) / 1.0e-4


#: Rain, ice and droplet numbers of an analysis, and the schemes whose rain and ice are Thompson's own species.
_ANALYSED_NUMBERS = (("qr", "nr", "rain"), ("qc", "nc", "cloud"), ("qi", "ni", "ice"))
_THOMPSON_ICE = frozenset({8, 28, 29, 38, 900})


def drop_lost_numbers(mp_physics: int, state) -> dict:
    """Set to zero, in place, analysed numbers that were lost on their way beside a mass that was kept.

    THE BREAKAGE THIS PREVENTS (3.0.20 before release).  HRRR's files hold its rain, ice and droplet numbers packed
    with a fixed step, so a small number comes out as zero or as a leftover of 1e-7 per kg.  Zeros were seeded from
    their mass; the leftovers were kept, and the start frame drew them: 1.6e-5 kg/kg of rain in drops of metres,
    102 dBZ.  Start of 21 May 2024 18 UTC over Iowa: 100 of the 105 columns above 60 dBZ on the first map were such
    cells, 222 of the 383 above 50 dBZ, dotted along the edges of the echoes; 5,240 cells in all.

    A number under half of what the scheme's largest particle needs for the mass is such a leftover (half, so that
    a cell the source model itself held at the limit is kept).  At zero the cold start sizes it from its mass, as it
    does the neighbours whose number was packed to nothing.  A scheme whose start seeds no number gets the number of
    the largest particle instead.  Ice is read for the schemes whose cloud ice is Thompson's.
    """
    seeded = {number for _, number in _closure_pairs(int(mp_physics))}
    counts = {}
    for mass_name, number_name, species in _ANALYSED_NUMBERS:
        mass, number = getattr(state, mass_name, None), getattr(state, number_name, None)
        if mass is None or number is None or (species == "ice" and int(mp_physics) not in _THOMPSON_ICE) or (
                species == "cloud" and number_name not in seeded):
            continue
        xp = _xp(number)
        least = _thompson_least_number(species)
        found = 0
        # A level at a time: the whole field's masks are several copies of a large domain.
        for level in range(number.shape[0]):
            q, n = xp.asarray(mass[level]), number[level]
            lost = (n > 0) & (n < xp.float32(0.5 * least) * q)
            count = int(lost.sum())
            if count:
                n[lost] = 0.0 if number_name in seeded else (xp.float32(least) * q[lost]).astype(n.dtype)
                found += count
        counts[number_name] = found
    return {"lost_number_cells": counts,
            "rule": "0 < number < half of the number of the scheme's largest particle for the mass"}


def temperature_from_theta(theta, pressure):
    """Absolute temperature from potential temperature and full pressure."""
    xp = _xp(theta)
    return (xp.asarray(theta, dtype=xp.float64)
            * (xp.asarray(pressure, dtype=xp.float64) / 1.0e5) ** (287.0 / 1004.5))


def density_from_state(pressure, temperature, qv):
    """Moist-air density from the equation of state (kg m^-3)."""
    xp = _xp(pressure)
    return (xp.asarray(pressure, dtype=xp.float64)
            / (287.0 * xp.asarray(temperature, dtype=xp.float64)
               * (1.0 + 0.608 * xp.asarray(qv, dtype=xp.float64))))


__all__ = [
    "HANDOVER_NUMBERS_KEY", "MORRISON_HANDOVER_NUMBERS", "close_numbers",
    "closure_active", "drop_lost_numbers",
    "density_from_state", "handover_number_pairs", "morrison_droplet_number",
    "morrison_number_per_kg", "graupel_moments",
    "temperature_from_theta",
]
