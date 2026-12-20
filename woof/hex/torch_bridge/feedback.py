# SPDX-License-Identifier: Apache-2.0
"""Differentiable, stepwise neural corrections for the regional split solver."""
from __future__ import annotations

from datetime import timedelta
import math

import torch

from ..ad.learned_correction import CAPS, ColumnInputs

FIELDS = ("theta", "qv", "u", "v")


def new_network(architecture, levels):
    """Create a trainable stepwise correction on the CPU for a specific grid depth."""
    from ..ad.learned_correction import _models
    models = _models()
    if architecture not in models or type(levels) is not int or levels < 2:
        raise ValueError("choose ColumnNet or PhysConvNetV2 with at least two levels")
    return models[architecture](c_in=17, n_lev=levels)


class RegionalCorrection:
    """Callable update for RegionalLayer(..., segment_steps=1, update=...).

    The network receives [cell,17,level] features and an auxiliary tropopause
    mask. The correction acts on the newly advanced state at the end of a
    segment. Use the network's own parameters in the optimizer. Geometry and
    time are fixed. Recompute the network slabs during reverse by default.
    """

    def __init__(self, layer, init, network, *, scale=1., caps=None, duration_steps=0, recompute=True):
        self.layer, self.network = layer, network
        self.scale, self.duration, self.recompute = scale, duration_steps, recompute
        if type(duration_steps) is not int or duration_steps < 0:
            raise ValueError("duration_steps must be zero or a positive integer")
        if isinstance(scale, torch.Tensor):
            if scale.ndim or not scale.is_floating_point():
                raise ValueError("scale needs a floating-point scalar")
        if not math.isfinite(float(scale.detach() if isinstance(scale, torch.Tensor) else scale)):
            raise ValueError("scale must be finite")
        caps = dict(zip(FIELDS, CAPS)) if caps is None else caps
        if set(caps) != set(FIELDS) or not all(math.isfinite(c) and c >= 0 for c in caps.values()):
            raise ValueError("supply finite nonnegative theta, qv, u and v limits")
        self.caps = tuple(caps[k] for k in FIELDS)
        self.inputs = ColumnInputs(init, layer.native.dt)
        self.inputs.prepare(layer.n_cells, layer.mesh.lat.device, layer.native.dt)
        if (self.inputs.zz.shape != layer.mesh.zz.shape or
                not torch.equal(self.inputs.zz, layer.mesh.zz.float()) or
                not torch.allclose(self.inputs.lat.rad2deg(), layer.mesh.lat.float(), atol=1.e-5)):
            raise ValueError("column geometry differs from the regional grid")
        delta = (self.inputs.lon.rad2deg() - layer.mesh.lon.float() + 180.).remainder(360.) - 180.
        if delta.abs().max() > 1.e-4:
            raise ValueError("column longitude differs from the regional grid")

    def rates(self, step, state):
        """Four physical rates on the live columns, in K/s, kg/kg/s and m/s²."""
        from torch.utils.checkpoint import checkpoint
        from .regional import ATM
        layer = self.layer
        layer._validate(state, ATM)
        if type(step) is not int or step < 0:
            raise ValueError("the correction clock needs a nonnegative step index")
        rho = state["rho"][:, :-1]
        theta_m = state["rho_theta"][:, :-1] / rho
        q = state["scalars"][0, :, :-1]
        east, north = layer.mesh.reconstruct(state["rho_u"][:, :-1] / layer._edge_mass(rho))
        utc = self.inputs.start + timedelta(seconds=step * self.inputs.dt)
        blocks = []
        for start in range(0, layer.n_cells, 4096):
            cols = slice(start, min(start+4096, layer.n_cells))

            def evaluate(th, water, density, u, v, cols=cols):
                # Bind cols here so that a checkpoint replays the original slab.
                x, aux = self.inputs._features(th, water, density, u, v, utc, cols)
                mask = aux["trop_mask"]
                pad = torch.nn.functional.pad
                extra = 4096 - x.shape[0]
                if extra:
                    x = pad(x, (0, 0, 0, 0, 0, extra))
                    aux = {"trop_mask": pad(mask, (0, extra))}
                prediction = self.network(x, aux)
                if prediction.shape != (4096, 4, layer.nz):
                    raise ValueError("a live correction must return [cell,4,level] rates")
                raw = prediction[:mask.shape[1]].float().permute(1, 2, 0)
                keep = mask * (layer.mesh.ring[cols] == 0).unsqueeze(0)
                return (raw * self.scale) * keep

            xs = tuple(x[:, cols] for x in (theta_m, q, rho, east, north))
            if self.recompute and torch.is_grad_enabled():
                blocks.append(checkpoint(evaluate, *xs, use_reentrant=False))
            else:
                blocks.append(evaluate(*xs))
        rates = torch.cat(blocks, dim=-1)
        return {k: x.clamp(-c, c) for k, x, c in zip(FIELDS, rates, self.caps)}

    def __call__(self, step, state):
        """Advance one time step's correction at the supplied end-of-step clock."""
        if self.duration and step > self.duration:
            return state
        r = self.rates(step, state)
        dt = self.inputs.dt
        du = self.layer.mesh.project(r["u"], r["v"])
        return self.layer.increments(state, theta=dt*r["theta"], qv=dt*r["qv"], wind=dt*du)
