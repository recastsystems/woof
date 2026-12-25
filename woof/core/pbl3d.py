"""Horizontal terms of MYNN's turbulence budget (``pbl3d_opt = 1``).

Experimental, opt-in, off by default.  Two parts, one switch:

* **The turbulent kinetic energy budget in three dimensions.**  Before each
  MYNN call, QKE gains the kinetic energy the horizontal mixing takes out of
  the resolved horizontal shear, is carried horizontally by the wind where
  the run does not already advect it (``bl_mynn_tkeadvect``), and loses the
  excess MYNN's floors keep alive in strongly stable air at a rate set by the
  anisotropy of the turbulence there (kernels/pbl3d.cu).
* **Anisotropic surface similarity.**  Over land in stable air MYNN's surface
  layer uses stability functions whose slopes follow the turbulence's
  anisotropy (Mosso, Calaf and Stiperski 2024, Q. J. R. Meteorol. Soc.,
  doi 10.1002/qj.4762, eqs. 11 and 12: 6.3 - 4.3 y for momentum, 6.7 - 10 y
  for heat) in place of one slope for every stable night, and z/L is solved
  again with them (``MYNN_SFCLAY_ANISO`` in kernels/mynn_surface.cu).  The
  anisotropy is diagnosed from the bulk Richardson number; it is not
  measured.  The neutral limit and every unstable or water column keep
  MYNN's words.

The horizontal fluxes of momentum, heat and moisture stay the dynamical
core's 2-D Smagorinsky mixing (``km_opt = 4``): one operator owns each flux.

Refused by name: a boundary layer or surface layer other than MYNN, a
``km_opt`` other than 4 (the production here is the energy that mixing
removes; without it energy would be made from nothing, and km_opt 2, 3 and 5
carry their own budget), and a domain run in tiles (the terms read the
neighbouring columns, and a tile's edge is not exchanged for them).  A domain
split across cards ([devices]) runs it: QKE crosses the seam with the rest of
the state every step.
"""
from __future__ import annotations

import numpy as np

_BLOCK = 256
#: K_h = (c dx)^2 S_h: never more than the dycore's own coefficient.
C_HORIZONTAL = 0.18
#: Ceiling on K_h (m2/s).
K_MAX = 800.0
#: Scale of the stable damping rate.
STRENGTH = 1.0
LABEL = ("experimental: horizontal shear production and transport of MYNN's "
         "QKE, and stability functions that follow the turbulence's anisotropy "
         "over stable land")


def validate(cfg) -> None:
    """Refuse a configuration the option's two parts cannot run in."""
    from woof.config import ConfigurationRefused
    from woof.explain import warn

    value = cfg.pbl3d_opt
    if type(value) is not int or value not in (0, 1):
        raise ConfigurationRefused(f"pbl3d_opt={value!r} must be 0 (off) or 1 (on)")
    if not value:
        return
    if int(cfg.bl_pbl_physics) != 5 or int(cfg.sf_sfclay_physics) != 5:
        raise ConfigurationRefused(
            "pbl3d_opt=1 adds terms to MYNN's turbulence budget and surface "
            "layer, so it needs bl_pbl_physics=5 and sf_sfclay_physics=5; got "
            f"{cfg.bl_pbl_physics} and {cfg.sf_sfclay_physics}")
    if cfg.mynn_sfclay_variant == "mynnsfc_b66187f":
        raise ConfigurationRefused(
            "pbl3d_opt=1 with mynn_sfclay_variant='mynnsfc_b66187f': that "
            "surface layer is a separate kernel without the anisotropic "
            "stability functions, so half of the option would not run; use "
            "'wrf_461' or 'gsl_wrf39'")
    if int(cfg.km_opt) != 4:
        raise ConfigurationRefused(
            "pbl3d_opt=1 needs km_opt=4: it returns to QKE the energy the 2-D "
            f"Smagorinsky mixing takes from the resolved wind, and km_opt={cfg.km_opt} "
            "runs no such mixing (0, 1) or carries its own energy budget (2, 3, 5)")
    warn("pbl3d_opt=1: " + LABEL, once=True)


def step_qke(u, v, theta, qv, zw, pblh, msf, qke, out, *, dx, dt, advect,
             c_horizontal=C_HORIZONTAL, k_max=K_MAX, strength=STRENGTH,
             wrap=(False, False)) -> None:
    """One launch of the QKE terms, ``qke`` to ``out`` (float32, (nz, ny, nx))."""
    from woof.core.kernels import get_kernel

    nz, ny, nx = qke.shape
    n = ny * nx
    F = np.float32
    get_kernel("pbl3d", "pbl3d_qke")(
        ((n + _BLOCK - 1) // _BLOCK, nz), (_BLOCK, 1),
        (u, v, theta, qv, zw, pblh, msf, qke, out, F(dx), F(dt), F(c_horizontal),
         F(k_max), F(strength), np.int32(nz), np.int32(ny), np.int32(nx),
         np.int32(bool(advect)), np.int32(bool(wrap[0])), np.int32(bool(wrap[1])),
         np.int32(0)))


def before_pbl(driver, atmosphere, cfg, itimestep: int) -> None:
    """Apply the terms to the QKE the coming MYNN call reads.

    MYNN builds QKE from nothing on its first call, so the terms start on the
    second.
    """
    import cupy as cp

    if int(itimestep) == 1:
        return
    state, fields = driver.state, driver.fields
    name = "qke_adv" if cfg.bl_mynn_tkeadvect else "qke"
    qke = fields[name]
    out = state.scratch(qke.shape, "pbl3d_qke")
    msf = cp.ascontiguousarray(cp.broadcast_to(
        cp.asarray(state.msft, dtype=cp.float32), qke.shape[1:]))
    step_qke(atmosphere["u"], atmosphere["v"], atmosphere["theta"],
             cp.ascontiguousarray(atmosphere["qv"]), atmosphere["z_interface"],
             fields["pblh"], msf, qke, out, dx=float(cfg.dx),
             dt=float(driver.bldt_seconds), advect=not cfg.bl_mynn_tkeadvect,
             c_horizontal=min(C_HORIZONTAL, float(cfg.c_s)),
             wrap=(not (cfg.specified or cfg.nested or cfg.open_x),
                   not (cfg.specified or cfg.nested or cfg.open_y)))
    qke[...] = out
