# SPDX-License-Identifier: Apache-2.0
"""Experimental DLPack binding of the compiled regional moist forward and reverse.

Only the native model sees the extra cell and edge. Each window is a PyTorch
node. Segments pass the clock and the lagged heating in both directions.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import math

import torch
from torch.autograd.function import once_differentiable

from .engine import to_engine, to_torch
from .remap import RV, RD, G, pressure
from .weather import PS, T2, TD2, U10, V10

ATM = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
LAND = ("tskin", "tsoil")
SURFACE = ("t2m", "q2m", "u10", "v10")


def _map(keys, tensors, cp):
    return {k: to_engine(v, cp) for k, v in zip(keys, tensors) if v is not None}


@contextmanager
def _driving(model, times, zones):
    if not times:
        yield
        return
    saved = model.boundary_times, model._boundary
    model.boundary_times, model._boundary = times, zones
    try:
        yield
    finally:
        model.boundary_times, model._boundary = saved


@dataclass(frozen=True)
class _Segment:
    model: object
    keys: tuple
    offset: int
    length: int
    times: tuple
    replay: bool
    record: bool

    def run(self, inputs, record):
        import cupy as cp
        k = len(self.keys)
        state = _map(self.keys, inputs[:k], cp)
        rate = inputs[k]
        zones = [_map(ATM, inputs[i:i+len(ATM)], cp) for i in range(k+1, len(inputs), len(ATM))]
        with _driving(self.model, self.times, zones):
            return self.model.forward_trajectory(
                state, self.length, store_for_adjoint=record, start_step=self.offset,
                initial_heating=None if rate is None else to_engine(rate, cp), carry_heating=True)


class _Forecast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, segment, *inputs):
        ctx.set_materialize_grads(False)
        ctx.segment = segment
        ctx.save_for_backward(*inputs)
        traj = segment.run(inputs, segment.record and not segment.replay)
        ctx.traj = None if segment.replay else traj
        end = tuple(to_torch(traj["endpoint"][k]) for k in segment.keys)
        heating = traj["final_heating"]
        return (*end, None if heating is None else to_torch(heating))

    @staticmethod
    @once_differentiable
    def backward(ctx, *g):
        import cupy as cp
        from ..ad.compiled.regional import interpolation_weights
        seg = ctx.segment
        model = seg.model
        inputs = ctx.saved_tensors
        traj = seg.run(inputs, True) if seg.replay else ctx.traj
        ends = _map(seg.keys, g[:-1], cp)
        rate = []  # the reverse of the one-step lag
        zones = [_map(ATM, inputs[i:i+len(ATM)], cp)
                 for i in range(len(seg.keys)+1, len(inputs), len(ATM))]
        bars = [{k: cp.zeros_like(v) for k, v in z.items()} for z in zones]

        def boundary(k, xbar):
            # Gather before the native reverse zeros the held boundary. This
            # is the transpose of the time interpolation in _clamp_boundary.
            for i, w in interpolation_weights(seg.times, k*model.dt):
                for key in ATM:
                    idx = model.bdy_edge_idx_d if key == "rho_u" else model.bdy_cell_idx_d
                    bars[i][key] += cp.float32(w) * xbar[key][..., idx]

        grad = model.adjoint_trajectory(
            traj, {seg.length: ends}, boundary_vjp=boundary if bars else None,
            final_heating_grad=None if g[-1] is None else to_engine(g[-1], cp),
            initial_heating_vjp=rate.append)
        g_rate = to_torch(rate[0]) if rate and rate[0] is not None else None
        return (None, *(to_torch(grad[k]) for k in seg.keys), g_rate,
                *(to_torch(row[k]) for row in bars for k in ATM))


class _Diagnose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, model, *inputs):
        import cupy as cp
        ctx.model = model
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*inputs)
        y, _ = model.diagnose_surface(_map(ATM + LAND, inputs, cp))
        return tuple(to_torch(y[k]) for k in SURFACE)

    @staticmethod
    @once_differentiable
    def backward(ctx, *g):
        import cupy as cp
        _, cache = ctx.model.diagnose_surface(_map(ATM + LAND, ctx.saved_tensors, cp))
        grad = ctx.model.diagnose_surface_adjoint(cache, _map(SURFACE, g, cp))
        return (None, *(to_torch(grad[k]) for k in ATM + LAND))


def _pad(v):
    return torch.cat((v, v[..., :1]), dim=-1).contiguous()


class CoupledState(torch.nn.Module):
    """Transform physical fields and native flux-form prognostics on a fixed mesh."""

    def __init__(self, mesh, scalar_names, terrain, *, padded=False):
        super().__init__()
        self.mesh, self.scalar_names, self.padded = mesh, tuple(scalar_names), padded
        self.nz, self.n_cells = mesh.zz.shape
        self.keys = ATM
        self.zb, self.zb3 = (torch.as_tensor(x, device=mesh.lat.device, dtype=torch.float32)
                             for x in (terrain.zb_cell, terrain.zb3_cell))
        # A cold file can reserve ten edge slots while the native terrain
        # uses only eight. Mesh.from_init masks unused slots with -1.
        width = self.zb.shape[-1]
        if self.zb.shape != self.zb3.shape:
            raise ValueError("the two terrain coefficient tables must have the same shape")
        if mesh.edges.shape[1] > width and (mesh.edges[:, width:] >= 0).any():
            raise ValueError("native terrain table lacks coefficients for an active edge")
        self._terrain_edges = mesh.edges[:, :width]

    def initial(self):
        raise ValueError("coupling global fields needs the native base state")

    def _interface(self, v):
        m = self.mesh
        return m.fzm[1:, None]*v[1:] + m.fzp[1:, None]*v[:-1]

    def _terrain(self, ru):
        # Same metric and upwind sign as rust_hostprep.correct_vertical_momentum.
        mesh = self.mesh
        cells = torch.arange(self.n_cells, device=ru.device)
        flux = self._interface(ru)
        total = 0
        for j, edge in enumerate(self._terrain_edges.unbind(1)):
            i = edge.clamp_min(0)
            f = flux.index_select(1, i)
            sign = torch.where(mesh.cells[i, 0] == cells, 1., -1.) * (edge >= 0)
            total = total + sign * (self.zb[1:self.nz, :, j]*f + self.zb3[1:self.nz, :, j]*f.abs())
        return total

    def _edge_mass(self, rho):
        ids = self.mesh.cells
        a = torch.nn.functional.pad(rho, (0, 1))
        i, j = torch.where(ids < 0, rho.shape[1], ids).unbind(1)
        return .5*(a.index_select(1, i) + a.index_select(1, j))

    def couple(self, state, *, base=None):
        """Physical dry rho, dry theta, dry mixing ratios and m/s to coupled MPAS momenta."""
        if base is None:
            base = self.initial()
        rho = state["rho"] / self.mesh.zz
        ru = state["u"] * self._edge_mass(rho)
        rw = (state["w"][1:-1]*self._interface(rho) - self._terrain(ru)) * self._interface(self.mesh.zz)
        scalars = torch.stack([state.get(n, base["scalars"][i, :, :self.n_cells])
                               for i, n in enumerate(self.scalar_names)])
        qv = scalars[0]
        rt = rho * (state["theta"] * (1 + RV/RD*qv))
        pad = _pad if self.padded else lambda x: x.contiguous()
        return {**base, "rho": pad(rho), "rho_theta": pad(rt), "rho_u": pad(ru),
                "rho_w": pad(torch.nn.functional.pad(rw, (0, 0, 1, 1))), "scalars": pad(scalars)}

    def physical(self, state):
        """Return unpadded physical fields, including the native surface diagnostics when available."""
        rho, rt, ru, rw, sc = (state[k][..., :-1] if self.padded else state[k] for k in ATM)
        w = (rw[1:-1]/self._interface(self.mesh.zz) + self._terrain(ru))/self._interface(rho)
        out = dict(zip(self.scalar_names, sc.unbind()))
        out.update(rho=rho*self.mesh.zz, theta=rt/rho/(1+RV/RD*out["qv"]),
                   u=ru/self._edge_mass(rho), w=torch.nn.functional.pad(w, (0,0,1,1)))
        wet = rho * (1 + sum(out[k] for k in ("qv","qc","qr","qi","qs","qg") if k in out))
        out[PS] = pressure(out)[0] + .5*G/self.mesh.rdzw[0]*(1.25*wet[0]-.25*wet[1])
        if LAND[0] in self.keys:
            from .training.station_loss import dewpoint
            s = self.surface(state)
            out.update({T2:s["t2m"], TD2:dewpoint(s["q2m"], out[PS]), U10:s["u10"], V10:s["v10"]})
        return out


class RegionalLayer(CoupledState):
    """An explicit regional solver, constructed on the current CUDA device.

    Pass an existing RegionalMoistCompiledModel or SimplifiedPhysicsRegionalModel.
    Inputs are the padded prognostics returned by initial() or couple(). A boundary
    sequence consists of (seconds since initialization, padded prognostics) pairs.
    """

    def __init__(self, model, mesh):
        super().__init__(mesh, model.scalar_names, model.terrain, padded=True)
        self.native = model
        if (model.nz, model.n_cells) != tuple(mesh.zz.shape) or model.n_edges != len(mesh.cells):
            raise ValueError("regional model and physical grid dimensions disagree")
        if model.pinned_snapshots:
            raise ValueError("use pinned_snapshots=False so two outstanding forecasts cannot overwrite one tape")
        self.keys = ATM + LAND if hasattr(model, "diagnose_surface") else ATM
        self.cell_index = to_torch(model.bdy_cell_idx_d).long()
        self.edge_index = to_torch(model.bdy_edge_idx_d).long()

    def initial(self):
        return {k: to_torch(v) for k, v in self.native.initial_state().items()}

    def surface(self, state):
        if LAND[0] not in self.keys:
            raise ValueError("2 m and 10 m diagnostics require the simplified surface physics")
        return dict(zip(SURFACE, _Diagnose.apply(self.native, *(state[k] for k in self.keys))))

    def _validate(self, state, fields):
        m = self.native
        for k in fields:
            x = state[k]
            shape = ((m.n_scalars,) if k == "scalars" else ())
            if k not in LAND:
                shape += (m.nz + int(k == "rho_w"),)
            shape += (m.n_edges_pad if k == "rho_u" else m.n_cells_pad,)
            if x.shape != shape or x.device != self.mesh.lat.device or x.dtype != torch.float32:
                raise ValueError(f"{k} needs {shape} float32 on {self.mesh.lat.device}")

    def relax(self, state, target, filter, seconds, *, fields=("theta", "qv", "wind")):
        """Nudge large scales of a coupled state toward a mapped AI frame.

        Use as a segment update with the elapsed seconds of that segment.
        Dry mass, land, exterior cells and boundary edges stay unchanged.
        Filter the geographic wind discrepancy, so an identical target has
        zero increment even when edge reconstruction is not invertible.
        """
        self._validate(state, ATM)
        self._validate(target, ATM)
        if (not fields or set(fields) - {"theta", "qv", "wind"} or
                not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("select theta, qv or wind and a positive interval in seconds")
        if filter.mesh is not self.mesh:
            raise ValueError("construct SpectralNudging on this model's mesh")
        factor = -math.expm1(-seconds/filter.timescale_s)
        rho, ref = state["rho"][:, :-1], target["rho"][:, :-1]
        q = state["scalars"][0, :, :-1]
        qref = target["scalars"][0, :, :-1]
        dtheta = dq = du = None
        if "theta" in fields:
            theta = state["rho_theta"][:, :-1] / rho / (1 + RV/RD*q)
            dtheta = factor*filter.lowpass(target["rho_theta"][:, :-1] / ref / (1 + RV/RD*qref) - theta)
        if "qv" in fields:
            dq = factor*filter.lowpass(qref-q)
        if "wind" in fields:
            ru = state["rho_u"][:, :-1]
            residual = target["rho_u"][:, :-1]/self._edge_mass(ref) - ru/self._edge_mass(rho)
            east, north = self.mesh.reconstruct(residual)
            du = factor*self.mesh.project(filter.lowpass(east), filter.lowpass(north))
        return self.increments(state, theta=dtheta, qv=dq, wind=du)

    def increments(self, state, *, theta=None, qv=None, wind=None):
        """Apply unpadded physical changes in K, kg/kg and normal m/s.

        Keep dry mass and physical vertical velocity. Hold the exterior,
        edge boundary and padding. The moisture floor prevents further
        removal from a dry column. The input dictionary is left untouched.
        """
        self._validate(state, ATM)
        out = dict(state)
        rho = state["rho"][:, :-1]
        live = self.mesh.ring == 0

        def held(x, original):
            return torch.cat((x, original[..., -1:]), -1)

        for key, x, expected in (("theta", theta, rho), ("qv", qv, rho), ("wind", wind, state["rho_u"][:, :-1])):
            if x is not None and (x.shape != expected.shape or x.device != rho.device or x.dtype != rho.dtype):
                raise ValueError(f"{key} increments need {tuple(expected.shape)} {rho.dtype} on {rho.device}")

        if theta is not None or qv is not None:
            r = RV/RD
            q = state["scalars"][0, :, :-1]
            rt = state["rho_theta"][:, :-1]
            dry = rt / rho / (1 + r*q)
            dtheta = torch.where(live, theta, 0.) if theta is not None else 0.
            dq = 0.
            if qv is not None:
                dq = torch.where(live, torch.maximum(qv, -q.clamp_min(0.)), 0.)
                water = held(q+dq, state["scalars"][0])
                out["scalars"] = torch.cat((water[None], state["scalars"][1:]))
            out["rho_theta"] = held(rt + rho*(dtheta*(1+r*(q+dq)) + dry*r*dq), state["rho_theta"])

        if wind is not None:
            ru = state["rho_u"][:, :-1]
            # edge_index includes the padded sentinel. Suppress all held edges.
            change = torch.nn.functional.pad(self._edge_mass(rho)*wind, (0,1)).index_fill(1,self.edge_index,0.)
            out["rho_u"] = state["rho_u"] + change
            shift = self._terrain(ru) - self._terrain(out["rho_u"][:, :-1])
            dw = torch.where(live, shift*self._interface(self.mesh.zz), 0.)
            out["rho_w"] = state["rho_w"] + torch.nn.functional.pad(dw, (0,1,1,1))
        return out

    def forward(self, state, steps, *, boundaries=(), segment_steps=None, offload=False, update=None,
                start_step=0, heating=None, return_heating=False):
        """Advance a state. A segment checkpoint replays its steps in backward.

        update(step, state) may return a differentiable state after each segment.
        Use segment_steps=1 for a neural correction at every step. The engine
        controls its lateral zone at the next step start.
        """
        if not isinstance(steps, int) or steps < 1 or not isinstance(start_step, int) or start_step < 0:
            raise ValueError("steps must be positive and start_step nonnegative integers")
        size = steps if segment_steps is None else segment_steps
        if not isinstance(size, int) or size < 1:
            raise ValueError("segment_steps must be a positive integer")
        times, zones = [], []
        for seconds, data in boundaries:
            self._validate(data, ATM)
            if not math.isfinite(seconds) or (times and seconds <= times[-1]):
                raise ValueError("boundary times must be finite and strictly increasing")
            times.append(float(seconds))
            for key in ATM:
                ids = self.edge_index if key == "rho_u" else self.cell_index
                zones.append(data[key].index_select(-1, ids))
        if heating is not None and (heating.shape != state["rho"].shape or heating.dtype != torch.float32 or
                                    heating.device != self.mesh.lat.device):
            raise ValueError("lagged heating must match the padded float32 cell field")
        with torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext():
            for offset in range(start_step, start_step+steps, size):
                self._validate(state, self.keys)
                length = min(size, start_step+steps-offset)
                args = (*(state[k] for k in self.keys), heating, *zones)
                record = torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in args)
                seg = _Segment(self.native, self.keys, offset, length, tuple(times),
                               segment_steps is not None and record, record)
                *values, heating = _Forecast.apply(seg, *args)
                state = dict(zip(self.keys, values))
                if update is not None:
                    state = update(offset + length, state)
        return (state, heating) if return_heating else state

    def close(self):
        self.native.close()
