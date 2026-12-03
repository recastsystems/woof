"""The GFS physics state on the card for suite gfs_v17 (RunConfig physics_order = "gfs_v17").

A CCPP host hands GFS physics one state: the step-start fields (``tgrs``, ``ugrs``, ``vgrs``,
``qgrs``; CCPP standard names ``physics_timestep_initial_*``) and the current state each scheme updates in
turn (``gt0``, ``gu0``, ``gv0``, ``gq0``; ``air_temperature``, ``x_wind``, ``y_wind``, ``tracer_concentration``,
``specific_humidity``, as ccpp-physics 8b1a0085's .meta files name them), with
pressures, exner and geopotential that stay fixed through the group.  This module builds that state
from the column route's MPAS state and turns the updated state back into the tendencies the dycore
takes.  Every array is named by its CCPP standard name (the reference harness's column files use the
same names), laid out as Fortran ``(horizontal_loop_extent, vertical_layer_dimension)``, which is
numpy ``(lev, ncol)``: index 0 is the lowest layer, interfaces have ``lev + 1`` rows.

Conventions (gfs_v17's choices; MPAS-in-UFS's own conversion is not implemented upstream):

* Water species are moist mass fractions ``q = r / (1 + r_v)`` from MPAS's dry mixing ratios ``r``,
  the basis ``mp_tempo``'s ``convert_dry_rho`` inverts (``qv_mp = spechum / (1 - spechum)``).
  Back: ``r = q / (1 - q_v)``.
* ``prsl`` and ``prsi`` are the column route's hydrostatic pressures; ``prslk`` is
  ``(prsl / 1e5) ** (con_rd / con_cp)`` with GFS's constants, as GFS's schemes expect; the
  temperature the dycore gets back is divided by MPAS's own exner, so theta is unchanged when T is.
* Geopotential is height above the ground times ``con_g`` (``phii`` = 0 at the surface, as GFS's get_phi_fv3
  makes it); the surface height above sea level is ``height_above_mean_sea_level``.

GFS constants from ccpp-physics 8b1a0085 ``physics/hooks/physcons.F90`` lines 55-99 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import cupy as cp

CON_G = 9.80665
CON_RD = 287.05
CON_RV = 461.50
CON_CP = 1004.6
CON_ROCP = CON_RD / CON_CP
CON_FVIRT = CON_RV / CON_RD - 1.0
CON_EPS = CON_RD / CON_RV

#: GFS v17 TEMPO's tracer order (the CCPP field table of the v17 TEMPO suite):
#: index n (1-based in Fortran) of tracer_concentration.
TRACERS = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "sgs_tke", "o3mr")
#: Our column state's names for them, where they differ.
ENGINE_NAMES = {"sgs_tke": "tke_edmf"}
#: Species that are mass or number per mass of air and so take the moist conversion.  TKE (m2 s-2)
#: is not a mixing ratio and passes unchanged.
_PER_MASS = frozenset({"qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "o3mr"})


def tracer_index(name: str) -> int:
    """GFS's 1-based index of a tracer (ntqv=1, ntcw=2, ntrw=3, ntiw=4, ntsw=5, ntgl=6, ntinc=7,
    ntrnc=8, ntke=9, ntoz=10)."""
    return TRACERS.index(name) + 1


@dataclass
class GfsState:
    """One GFS physics state; ``fields`` maps CCPP standard names to device arrays."""

    fields: dict = field(default_factory=dict)
    present: tuple = ()          # which TRACERS the column state carries
    dtype: object = cp.float64

    def __getitem__(self, name):
        return self.fields[name]

    def __contains__(self, name):
        return name in self.fields

    @property
    def ncol(self) -> int:
        return int(self.fields["air_temperature"].shape[1])

    @property
    def nlev(self) -> int:
        return int(self.fields["air_temperature"].shape[0])


def _cols(array, dtype):
    """(nz, ny, nx) or (nz, ncol) -> contiguous (nz, ncol) in ``dtype`` (a copy)."""
    a = cp.asarray(array)
    if a.ndim == 3:
        a = a.reshape(a.shape[0], -1)
    return cp.ascontiguousarray(a, dtype=dtype).copy()


def from_column_state(atmosphere: Mapping[str, cp.ndarray], scalars: Mapping[str, cp.ndarray], *,
                      dtype=cp.float64) -> GfsState:
    """Build the step-start GFS state from the phase-one atmosphere and the transported scalars.

    ``atmosphere`` is the driver's phy_prep mapping (``temperature``, ``u``, ``v``, ``pressure``,
    ``p_interface``, ``z_interface``, ``exner``); ``scalars`` maps our scalar names to dry mixing
    ratios (missing GFS tracers are held at zero and reported in ``present``).
    """
    f = {}
    t = _cols(atmosphere["temperature"], dtype)
    f["physics_timestep_initial_air_temperature"] = t
    f["air_temperature"] = t.copy()
    for key, name in (("u", "x_wind"), ("v", "y_wind")):
        a = _cols(atmosphere[key], dtype)
        f["physics_timestep_initial_" + name] = a
        f[name] = a.copy()
    prsl = _cols(atmosphere["pressure"], dtype)
    prsi = _cols(atmosphere["p_interface"], dtype)
    f["air_pressure"] = prsl
    f["air_pressure_at_interface"] = prsi
    f["surface_air_pressure"] = prsi[0].copy()
    f["air_pressure_difference_between_midlayers"] = prsi[:-1] - prsi[1:]
    f["dimensionless_exner_function"] = (prsl / dtype(1.0e5)) ** dtype(CON_ROCP)
    f["dimensionless_exner_function_at_interface"] = (prsi / dtype(1.0e5)) ** dtype(CON_ROCP)
    zi = _cols(atmosphere["z_interface"], dtype)
    # GFS's geopotential is above the ground: get_prs_fv3/get_phi_fv3 start phii(:,1) = 0, and SA-TKE-EDMF, SAMF
    # and the drag read phil/phii as heights above the surface.  MPAS's z_interface is above sea level.  THE
    # BREAKAGE THIS PREVENTS (int2:end-to-end, 1 Dec, 2,048 c55 columns): handed MSL, every land column (1,113 of
    # 2,048) gave the schemes a surface geopotential of terrain*g, up to 51,468 m2 s-2.
    f["height_above_mean_sea_level"] = zi[0].copy()
    phii = (zi - zi[0]) * dtype(CON_G)
    f["geopotential_at_interface"] = phii
    f["geopotential"] = dtype(0.5) * (phii[:-1] + phii[1:])
    # The MPAS exner the dycore's theta uses, kept to convert temperature back.
    f["_mpas_exner"] = _cols(atmosphere["exner"], dtype)

    nlev, ncol = t.shape
    q = cp.zeros((len(TRACERS), nlev, ncol), dtype=dtype)
    present = []
    rv = None
    src = scalars.get("qv")
    if src is None:
        src = atmosphere.get("qv")
    if src is not None:
        # The vapour mixing ratio of the moist conversion, never negative, as the forecast's host takes it
        # (GfsV17Host._atmosphere: rv = max(qv, 0); the tracer itself keeps its sign).  THE BREAKAGE THIS
        # PREVENTS: where the start carries a negative vapour word the two hand-overs gave every tracer of that
        # cell another fraction, so the coupled step's first step was not the forecast's there.
        rv = cp.maximum(_cols(src, dtype), dtype(0.0))
    for n, name in enumerate(TRACERS):
        src = scalars.get(ENGINE_NAMES.get(name, name))
        if src is None and name == "qv":
            src = atmosphere.get("qv")
        if src is None:
            continue
        present.append(name)
        r = _cols(src, dtype)
        q[n] = r / (dtype(1.0) + rv) if (name in _PER_MASS and rv is not None) else r
    # Fortran (col, lev, ntrac) is numpy (ntrac, lev, col): tracer n is q[n-1].
    f["physics_timestep_initial_tracer_concentration"] = q
    f["tracer_concentration"] = q.copy()
    f["physics_timestep_initial_specific_humidity"] = q[0]
    f["specific_humidity"] = f["tracer_concentration"][0]
    # The process-split running sums (tend_opt 2) the GFS_*_generic_post interstitials add to and
    # GFS_GWD_generic_post applies (tend_opt 3).
    for name in ("air_temperature", "x_wind", "y_wind"):
        f["process_split_cumulative_tendency_of_" + name] = cp.zeros_like(t)
    f["process_split_cumulative_tendency_of_tracers"] = cp.zeros_like(q)
    # The step-start fields the forecast's host sets beside these every step (woof.core.gfs_v17_host.GfsV17Host.
    # _atmosphere, the same arithmetic): the surface exner function, its ratio to the lowest layer's, the lowest
    # layer's height above the ground and, when the column state carries the vertical wind and the dry density,
    # omega.  THE BREAKAGE THIS PREVENTS (the derivative doors' first card run, 120 km x1.40962 from GFS 2024-05-21
    # 00Z, 1 Dec): this hand-over left surface_dimensionless_exner_function at the start pool's value (0), and
    # SA-TKE-EDMF ran off its arrays on the window's first step (CUDA illegal address); omega stayed at the pool's.
    exi0 = (prsi[0] / dtype(1.0e5)) ** dtype(CON_ROCP)
    f["surface_dimensionless_exner_function"] = exi0
    f["ratio_of_exner_function_between_midlayer_and_interface_at_lowest_model_layer"] = (
        exi0 / ((prsl[0] / dtype(1.0e5)) ** dtype(CON_ROCP)))
    f["height_above_ground_at_lowest_model_layer"] = dtype(0.5) * (zi[1] - zi[0])
    # The lowest layer's specific humidity, which the host sets there too (tr[0][0]): the surface layer, NSST and
    # Noah-MP read it under its own name, and a pool that carries an array of that name (the forecast host's does)
    # hides any slice of the tracers.  THE BREAKAGE THIS PREVENTS (the window's forward against the forecast door's
    # own step, 60 km x1.163842 from GFS 2024-05-21 00Z, 2 Dec): this hand-over left it at the start pool's 0 in
    # all 163,842 columns, so the coupled step evaporated into completely dry air: the surface moisture flux was
    # 3.1 times the forecast's in the mean and 6.7 times at an open-ocean column that ran away within four steps.
    f["physics_timestep_initial_specific_humidity_at_surface_adjacent_layer"] = q[0][0].copy()
    if "w" in atmosphere and "rho_dry" in atmosphere and "qv" in scalars:
        wi = _cols(atmosphere["w"], dtype)
        rho = _cols(atmosphere["rho_dry"], dtype) * (dtype(1.0) + rv)
        f["lagrangian_tendency_of_air_pressure"] = -rho * dtype(CON_G) * (dtype(0.5) * (wi[1:] + wi[:-1]))
    return GfsState(fields=f, present=tuple(present), dtype=dtype)


def tendencies(state: GfsState, dt: float) -> dict[str, cp.ndarray]:
    """The group's tendencies in the column route's terms: dtheta/dt (K s-1, dry theta at MPAS's
    exner), du/dt, dv/dt (m s-2) and, per carried tracer, d(r)/dt of the dry mixing ratio."""
    f = state.fields
    d = state.dtype
    rdt = d(1.0) / d(dt)
    out = {
        "dtheta": (f["air_temperature"] - f["physics_timestep_initial_air_temperature"]) / f["_mpas_exner"] * rdt,
        "du": (f["x_wind"] - f["physics_timestep_initial_x_wind"]) * rdt,
        "dv": (f["y_wind"] - f["physics_timestep_initial_y_wind"]) * rdt,
    }
    q0 = f["physics_timestep_initial_tracer_concentration"]
    q1 = f["tracer_concentration"]
    # The same arithmetic, in the same order, as the forecast host's (GfsV17Host.phase_one): the two reciprocals
    # once, each fraction times its reciprocal, then the difference times 1/dt.  THE BREAKAGE THIS PREVENTS: a
    # quotient in place of the product by a reciprocal differs in the last place of binary64, and after the
    # hand-over's rounding to binary32 the dynamics took a tendency that was not the forecast's in some words.
    one = d(1.0)
    inv1 = one / (one - q1[0])
    inv0 = one / (one - q0[0])
    for name in state.present:
        n = TRACERS.index(name)
        if name in _PER_MASS:
            out["d" + name] = (q1[n] * inv1 - q0[n] * inv0) * rdt
        else:
            out["d" + name] = (q1[n] - q0[n]) * rdt
    return out


def apply(state: GfsState, dt: float, *, ten_t=None, ten_u=None, ten_v=None, ten_q=None) -> None:
    """``tend_opt = 1``: the new state advances by dt times a scheme's tendencies, as the
    ``GFS_*_generic_post`` interstitials do (gt0 = gt0 + dtp*ten_t, ...)."""
    f = state.fields
    d = state.dtype(dt)
    if ten_t is not None:
        f["air_temperature"] += d * ten_t
    if ten_u is not None:
        f["x_wind"] += d * ten_u
    if ten_v is not None:
        f["y_wind"] += d * ten_v
    if ten_q is not None:
        f["tracer_concentration"] += d * ten_q
