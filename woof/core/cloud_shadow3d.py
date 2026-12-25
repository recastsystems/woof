"""Three-dimensional cloud shadows at the surface (``cloud_shadow_3d = 1``).

Experimental, opt-in, off by default.  A column radiation scheme puts a
cloud's shadow straight under the cloud.  With this switch the surface direct
beam is attenuated by the cloud on the slanted path from the cell to the sun,
read from the neighbouring columns, and the cloud-scattered diffuse light is
spread over the disc of surface it reaches, so a clear gap beside a cloud is
lit by the cloud's side (kernels/cloud_shadow3d.cu gives the equations and
the papers).

It runs right after each radiation call and changes the shortwave that
reaches the ground: SWDOWN, SWDDIR, SWDDIF, SWDDNI, GSW, the visible and
near-infrared splits, SWDNB and SWUPB.  The heating rates in the air and the
fluxes at the top stay the scheme's, so the shadow is moved at the surface
only.  Nothing is rescaled.  Over a flat domain away from its edges the diffuse
part is conserved, and so is the direct part of one cloud layer under a uniform
beam; clouds that stood over one another and no longer do along the slanted path
intercept more of it, as they do in nature.

The cloud is the one the radiation call read: the resolved species with the
microphysics' effective radii, and MYNN's sub-grid cloud through the scheme's
own merge.  The condensate and radii say where in the column the cloud stands;
each column's optical depth is then set so that its vertical transmission is the
one the scheme's own direct flux shows, cloud fraction included.  The sun is the
call's own (the interval midpoint).

Refused by name: a shortwave scheme other than RRTMG / RTE+RRTMGP
(``ra_sw_physics = 4``, the one that returns the direct and diffuse fluxes and
the clear-sky flux), FARMS (``swint_opt = 2`` rebuilds the surface shortwave
from each column's own cloud every step), and a domain run in tiles or split
across cards (the ray leaves the slab).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

_BLOCK = 128
LABEL = ("experimental: the surface shortwave is moved onto the slanted path "
         "to the sun; heating rates in the air stay the column scheme's")


def validate(cfg) -> None:
    """Refuse a configuration in which the switch would not do what it says."""
    from woof.config import radiation_scheme_ids
    from woof.config import ConfigurationRefused
    from woof.explain import warn

    value = cfg.cloud_shadow_3d
    if type(value) is not int or value not in (0, 1):
        raise ConfigurationRefused(
            f"cloud_shadow_3d={value!r} must be 0 (off) or 1 (on)")
    if not value:
        return
    shortwave = radiation_scheme_ids(cfg)[1]
    if shortwave != 4:
        raise ConfigurationRefused(
            "cloud_shadow_3d=1 needs ra_sw_physics=4 (RRTMG or RTE+RRTMGP): it "
            "moves the direct beam and spreads the diffuse light, and "
            f"ra_sw_physics={shortwave} returns neither flux apart")
    if int(cfg.swint_opt) == 2:
        raise ConfigurationRefused(
            "cloud_shadow_3d=1 with swint_opt=2: FARMS rebuilds the surface "
            "shortwave every step from each column's own cloud, which would "
            "erase the moved shadows; use swint_opt 0 or 1")
    warn("cloud_shadow_3d=1: " + LABEL, once=True)


def scratch_shapes(nz: int, ny: int, nx: int) -> dict[str, tuple[int, ...]]:
    """The work arrays of one call, by name, with their exact shapes.

    The forecast draws each from ``DomainState.scratch`` as ``cs3d_`` + name.
    """
    mass, plane = (nz, ny, nx), (ny, nx)
    return {"tau": mass, "source": mass, "qcb": mass,
            "qib": mass, "zero": mass,
            "column": plane, "scattered": plane,
            "through": plane, "arriving": plane,
            "east": plane, "north": plane, "cells": plane}


def _blocks(n: int):
    return ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,)


def redistribute(*, qc, qi, qs, qcb, qib, rec, rei, res, rho, dz, zw, cosz,
                 east, north, cells, direct, diffuse, clear, scratch,
                 wrap=(False, False)):
    """``(direct, diffuse)`` on the slanted path, as new (ny, nx) arrays.

    Every input is a C-contiguous float32 device array: condensate, density
    and layer depth (nz, ny, nx), interface height ``zw`` (nz+1, ny, nx) in
    metres, and planes.  ``east``/``north`` are grid cells per metre toward
    the sun along x and y, ``cells`` grid cells per metre.  ``scratch`` maps
    the :func:`scratch_shapes` names to arrays.
    """
    import cupy as cp
    from woof.core.kernels import get_kernel

    nz, ny, nx = qc.shape
    n = ny * nx
    sizes = (np.int32(nz), np.int32(ny), np.int32(nx))
    wraps = (np.int32(bool(wrap[0])), np.int32(bool(wrap[1])))
    s = scratch
    launch = lambda name, args: get_kernel("cloud_shadow3d", name)(*_blocks(n), args)
    launch("cloud_shadow3d_layers",
           (qc, qi, qs, qcb, qib, rec, rei, res, rho, dz, cosz, direct,
            diffuse, clear, s["tau"], s["source"], s["column"],
            s["scattered"], *sizes))
    launch("cloud_shadow3d_slant",
           (s["tau"], zw, cosz, east, north, s["through"], *sizes, *wraps))
    launch("cloud_shadow3d_ring",
           (s["source"], zw, cells, s["arriving"], *sizes, *wraps))
    direct_out = cp.empty((ny, nx), dtype=cp.float32)
    diffuse_out = cp.empty((ny, nx), dtype=cp.float32)
    launch("cloud_shadow3d_flux",
           (cosz, direct, diffuse, clear, s["column"], s["through"],
            s["scattered"], s["arriving"], direct_out, diffuse_out,
            np.int32(n)))
    return direct_out, diffuse_out


class CloudShadow3D:
    """One domain's shadow stage: its geography, and the call after radiation.

    It holds latitude, longitude and the run's start time and nothing a step
    writes; the fields it changes are the driver's own, so a checkpoint needs
    nothing from it (woof/io/restart.py classifies it as rebuilt).
    """

    def __init__(self, *, start_time, latitude, longitude, shape):
        import cupy as cp
        self.shape = tuple(int(v) for v in shape)
        self.start_time = start_time
        self.latitude_deg, self.longitude_deg = (
            cp.ascontiguousarray(cp.broadcast_to(
                cp.asarray(value, dtype=cp.float32), self.shape))
            for value in (latitude, longitude))

    def sun(self, state, cfg, scratch):
        """``(cosz, east, north, cells)`` for this radiation call's sun."""
        import cupy as cp
        from woof.config import effective_radt_minutes
        from datetime import timedelta
        from woof.core.solar import radiation_calendar, solar_geometry_device

        generation = getattr(cfg, "solar_generation", "wrf_480")
        julian, xtime, gmt = radiation_calendar(
            self.start_time, float(state.elapsed_seconds), generation=generation)
        middle = np.float32(xtime + np.float32(effective_radt_minutes(cfg))
                            * np.float32(0.5))
        ds, cosz, hour = solar_geometry_device(
            julian, middle, gmt, self.latitude_deg, self.longitude_deg,
            generation=generation,
            year=(self.start_time + timedelta(seconds=float(state.elapsed_seconds))).year)
        cosz, hour = cosz.reshape(self.shape), hour.reshape(self.shape)
        phi = self.latitude_deg * cp.float32(np.pi / 180.0)
        # Toward the sun, east and north, then onto the grid's own axes.
        east = -cp.cos(ds[0]) * cp.sin(hour)
        north = cp.cos(phi) * cp.sin(ds[0]) - cp.sin(phi) * cp.cos(ds[0]) * cp.cos(hour)
        length = cp.maximum(cp.sqrt(east * east + north * north), cp.float32(1.0e-6))
        sina, cosa, msf = (cp.broadcast_to(cp.asarray(getattr(state, name), dtype=cp.float32), self.shape)
                           for name in ("sina", "cosa", "msft"))
        cells = scratch["cells"]
        cells[...] = msf / cp.float32(cfg.dx)
        scratch["east"][...] = (east * cosa + north * sina) / length * cells
        scratch["north"][...] = (north * cosa - east * sina) / length * msf / cp.float32(cfg.dy)
        return cp.ascontiguousarray(cosz), scratch["east"], scratch["north"], cells

    def after_radiation(self, result, *, atmosphere, fields, state, cfg, itimestep):
        """``result`` with its surface shortwave redistributed."""
        import cupy as cp
        from woof.core.mynn_radiation import merge_mynn_bl_clouds

        nz, ny, nx = atmosphere["qc"].shape
        if result.swddif is None or result.boundary_fluxes is None \
                or "swdnbc" not in result.boundary_fluxes:
            raise ValueError(
                "cloud_shadow_3d=1 needs the shortwave scheme's surface "
                "diffuse flux (SWDDIF) and clear-sky flux (SWDNBC), and the "
                "attached radiation returned none")
        swdown = result.swdown
        scratch = {name: state.scratch(shape, f"cs3d_{name}")
                   for name, shape in scratch_shapes(nz, ny, nx).items()}
        zero = scratch["zero"]
        zero[...] = 0.0
        qc, qi, qs = atmosphere["qc"], atmosphere["qi"], atmosphere["qs"]
        # MYNN's sub-grid cloud through the radiation's own merge, kept apart
        # because the microphysics has no radius for it.
        qcb, qib = scratch["qcb"], scratch["qib"]
        qcb[...], qib[...] = qc, qi
        merge_mynn_bl_clouds(
            qcb, qib, None, qc_bl=fields.get("qc_bl"), qi_bl=fields.get("qi_bl"),
            cldfra_bl=fields.get("cldfra_bl"), bl_pbl_physics=int(cfg.bl_pbl_physics),
            icloud_bl=int(cfg.icloud_bl), itimestep=int(itimestep),
            bl_mynn_version=cfg.bl_mynn_version, temperature=atmosphere["temperature"])
        qcb -= qc
        qib -= qi
        # The slanted beam's optical depth is 3/2 mass / (density of solid ice or water * r).
        from woof.core.ice_size import surface_radii
        radius = {name: zero if value is None else value for name, value in surface_radii(
            cp, cfg, cfg.mp_physics, {name: getattr(state, name, None) for name in ("effc", "effi", "effs")}).items()}
        cosz, east, north, cells = self.sun(state, cfg, scratch)
        if result.coszen is not None:
            cosz = cp.ascontiguousarray(result.coszen)
        flat = lambda value: cp.ascontiguousarray(cp.asarray(value, dtype=cp.float32))
        diffuse = flat(result.swddif)
        direct = flat(result.swddir if result.swddir is not None
                      else cp.maximum(swdown - diffuse, cp.float32(0.0)))
        clear = flat(result.boundary_fluxes["swdnbc"]).reshape(ny, nx)
        new_direct, new_diffuse = redistribute(
            qc=flat(qc), qi=flat(qi), qs=flat(qs), qcb=qcb, qib=qib,
            rec=flat(radius["effc"]), rei=flat(radius["effi"]), res=flat(radius["effs"]),
            rho=flat(atmosphere["rho"]), dz=flat(atmosphere["dz"]),
            zw=flat(atmosphere["z_interface"]), cosz=cosz, east=east, north=north,
            cells=cells, direct=direct, diffuse=diffuse, clear=clear, scratch=scratch,
            wrap=(not (cfg.specified or cfg.nested or cfg.open_x),
                  not (cfg.specified or cfg.nested or cfg.open_y)))
        total = new_direct + new_diffuse
        lit = swdown > cp.float32(0.0)
        # GSW and the upward flux keep the albedo the call ran with.
        ratio = cp.where(lit, total / cp.where(lit, swdown, cp.float32(1.0)), cp.float32(1.0))
        new_swdown = cp.where(lit, total, swdown)
        boundary = dict(result.boundary_fluxes)
        for name in ("swdnb", "swupb"):
            if name in boundary:
                boundary[name] = boundary[name] * ratio.reshape(boundary[name].shape)
        changes = dict(swdown=new_swdown, swddif=cp.where(lit, new_diffuse, diffuse),
                       boundary_fluxes=boundary)
        if result.swddir is not None:
            changes["swddir"] = cp.where(lit, new_direct, direct)
        if result.gsw is not None:
            changes["gsw"] = result.gsw * ratio
        if result.spectral_surface is not None:
            changes["spectral_surface"] = _spectral(
                result.spectral_surface, direct, diffuse, new_direct, new_diffuse)
        return replace(result, **changes)


def _spectral(spectral, direct, diffuse, new_direct, new_diffuse):
    """The four visible / near-infrared fluxes at the moved totals.

    A cell that had no direct beam has no ratio to scale by: the beam that
    reaches it now splits 0.44 visible, 0.56 near-infrared.
    """
    import cupy as cp
    out = {}
    for name, value in spectral.items():
        old, new = ((direct, new_direct) if name.endswith("dir") else (diffuse, new_diffuse))
        share = cp.float32(0.44 if name.startswith("swvis") else 0.56)
        plane = value.reshape(old.shape)
        scaled = cp.where(old > cp.float32(1.0),
                          plane * new / cp.maximum(old, cp.float32(1.0)), share * new)
        out[name] = scaled.astype(cp.float32).reshape(value.shape)
    return out


def attach(driver, cfg, *, shape, latitude, longitude, start_time) -> None:
    """Put the stage on ``driver`` and ask the radiation for its diffuse flux."""
    if latitude is None or longitude is None or start_time is None:
        raise ValueError(
            "cloud_shadow_3d = 1 needs the domain's latitude, longitude and UTC "
            "start time: the shadow falls away from the local sun")
    from woof.core.topo_radiation import request_surface_diffuse
    driver.cloud_shadow3d = CloudShadow3D(
        start_time=start_time, latitude=latitude, longitude=longitude, shape=shape)
    request_surface_diffuse(driver.radiation_callable)
