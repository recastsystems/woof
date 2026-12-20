# SPDX-License-Identifier: Apache-2.0
"""Experimental radar line-of-sight winds and a loss for folded velocities."""
from __future__ import annotations

import math

import torch

from .remap import Stencil, _xyz


class DopplerGates:
    """Fixed radar gate locations and local beam directions on one Hex mesh.

    Supply parallel vectors of geographic degrees, heights above sea level
    in metres, clockwise azimuths from true north and elevations above the
    horizontal. Directions are local at each gate, including any refraction
    and Earth curvature chosen by the user. Positive velocity is away from
    the instrument. The position, coverage and quality flags are fixed.
    """

    def __init__(self, mesh, lat, lon, height, azimuth, elevation):
        def fixed(x):
            v = torch.as_tensor(x, dtype=mesh.lat.dtype, device=mesh.lat.device)
            if v.requires_grad or v.ndim != 1 or not v.numel() or not torch.isfinite(v).all():
                raise ValueError("radar geometry needs fixed, finite, nonempty vectors")
            return v

        lat, lon, height, az, el = map(fixed, (lat, lon, height, azimuth, elevation))
        if (any(x.shape != lat.shape for x in (lon, height, az, el)) or
                (lat.abs() > 90).any() or (el.abs() > 90).any()):
            raise ValueError("give one geographic position and beam direction per gate")
        self.mesh = mesh
        cells = Stencil.points(mesh.lat, mesh.lon, lat, lon)
        self.cell = cells.index
        near = self.cell[:, 0]
        chord = (_xyz(lat, lon) - _xyz(mesh.lat[near], mesh.lon[near])).norm(dim=-1)
        # Interpolate in each terrain-following column separately. Exclude
        # boundary and subterranean samples before normalizing the footprint.
        centers = .5 * (mesh.z[1:] + mesh.z[:-1])
        valid = ((mesh.ring[self.cell] == 0) & (height[:, None] >= centers[0, self.cell])
                 & (height[:, None] <= centers[-1, self.cell]))
        weights = cells.weight * valid
        total = weights.sum(1)
        self.support = ((total > 0) & (mesh.ring[near] == 0)
                        & (chord * 6371229. < 2*mesh.area[near].sqrt()))
        self.weight = (weights / total.clamp_min(1.e-30)[:, None]).to(lat)
        # Bound setup memory even for a volume with millions of gates.
        above = []
        for j, h in zip(self.cell.split(16384), height.split(16384)):
            above.append((centers[:, j] < h[None, :, None]).sum(0).clamp(1, len(centers)-1))
        self.hi = torch.cat(above)
        lower = centers[self.hi-1, self.cell]
        upper = centers[self.hi, self.cell]
        self.mix = ((height[:, None] - lower)/(upper-lower)).clamp(0, 1)
        a, e = az.deg2rad(), el.deg2rad()
        self.direction = (a.sin()*e.cos(), a.cos()*e.cos(), e.sin())

    def sample(self, field):
        """Sample an unpadded mass-level field. Unsupported gates return NaN."""
        if field.shape != self.mesh.zz.shape or field.device != self.cell.device:
            raise ValueError("expected a mass-level field on this mesh")
        lo = field[self.hi-1, self.cell]
        hi = field[self.hi, self.cell]
        value = ((lo + self.mix*(hi-lo))*self.weight).sum(-1)
        return torch.where(self.support, value, torch.nan)

    def __call__(self, state, *, fall_speed=0.):
        """Radial velocity from physical edge u and interface w, in m/s.

        Optional positive-downward fall speed is scalar or one value per gate.
        The default represents the radial component of air motion.
        """
        east, north = self.mesh.reconstruct(state["u"])
        w = state["w"]
        if w.shape != self.mesh.z.shape:
            raise ValueError("expected unpadded interface vertical velocity")
        fall = torch.as_tensor(fall_speed, device=w.device, dtype=w.dtype)
        if fall.ndim and fall.shape != self.support.shape:
            raise ValueError("fall speed needs a scalar or one value per gate")
        u, v, up = self.direction
        return (u*self.sample(east) + v*self.sample(north)
                + up*(self.sample(.5*(w[1:]+w[:-1])) - fall))

    def loss(self, predicted, observed, *, nyquist=None, valid=None):
        """Mean squared velocity error or a periodic loss with period 2*Nyquist.

        The periodic form agrees with squared error near zero. Aliased
        observations alone cannot select the correct fold. Supply a
        fixed boolean quality mask to remove suspect returns.
        """
        obs = torch.as_tensor(observed, device=predicted.device, dtype=predicted.dtype)
        if predicted.shape != self.support.shape or obs.shape != predicted.shape:
            raise ValueError("give one predicted and observed radial velocity per gate")
        live = self.support & torch.isfinite(obs)
        if valid is not None:
            mask = torch.as_tensor(valid, device=live.device)
            if mask.shape != live.shape or mask.dtype != torch.bool:
                raise ValueError("give a boolean quality flag per gate")
            live = live & mask
        if not live.any():
            raise ValueError("no usable radar gates")
        error = predicted[live] - obs[live]
        if nyquist is not None:
            n = torch.as_tensor(nyquist, device=obs.device, dtype=obs.dtype)
            if n.ndim:
                if n.shape != live.shape:
                    raise ValueError("Nyquist velocity needs a scalar or one value per gate")
                n = n[live]
            if not (torch.isfinite(n) & (n > 0)).all():
                raise ValueError("Nyquist velocities must be positive and finite")
            k = (.5*math.pi)/n
            error = (error*k).sin()/k
        return error.square().mean()
