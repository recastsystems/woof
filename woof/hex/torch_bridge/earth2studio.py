# SPDX-License-Identifier: Apache-2.0
"""A labelled, differentiable forecast window for Earth2Studio 1.0 arrays.

One bound Hex case has one forecast clock. Preserve the initialization of
an upstream model and advance its lead, even when Hex starts at lead > 0.
"""
from __future__ import annotations

import numpy as np
import torch

from .weather import Channels


class HexForecast(torch.nn.Module):
    """Adapt a bound HexForWeatherForecasting to one Earth2Studio window.

    Input and parent are DataArrays. Output uses Earth2Studio's torch
    backend to retain autograd. A regional run requires the parent's
    prediction at the output time for points outside its domain.
    """

    def __init__(self, model, mapping, names, *, north_first=True, carry=()):
        super().__init__()
        if model.geometry is None or mapping.mesh is not model.geometry.mesh:
            raise ValueError("bind the case first and construct StateMap with model.geometry.mesh")
        self.hex, self.mapping = model, mapping
        self.channels = Channels(mapping.grid, "earth2studio", names, north_first=north_first, carry=carry)
        if model.layer is not None:
            from ..ad_doors import _init_xtime
            origin = _init_xtime(str(model.layer.native.start_nc))
            dt = model.layer.native.dt
        else:
            origin = getattr(model.window.physics_op, "start_time", None)
            dt = model.window.dt
        if origin is None:
            raise ValueError("the bound solver needs a known UTC start time")
        self.origin = np.datetime64(origin, "ns")
        self.duration = np.timedelta64(round(model.config.steps * dt * 1.e9), "ns")
        if self.duration <= np.timedelta64(0, "ns"):
            raise ValueError("the configured forecast duration must be positive")

    def input_coords(self):
        """A coordinate-only signature for a case initialized at lead zero."""
        from earth2studio.utils import coord_array
        grid = self.mapping.grid
        lat = grid.latitude.detach().cpu().numpy()
        return coord_array(("time", "lead_time", "variable", "lat", "lon"), {
            "time": np.array([self.origin]), "lead_time": np.array([np.timedelta64(0, "ns")]),
            "variable": np.asarray(self.channels.names),
            "lat": lat[::-1].copy() if self.channels.north_first else lat,
            "lon": grid.longitude.detach().cpu().numpy().copy(),
        })

    def _check(self, x, valid):
        if tuple(x.dims[-5:]) != ("time", "lead_time", "variable", "lat", "lon"):
            raise ValueError("expected trailing time, lead_time, variable, lat, lon dimensions")
        if any(n != 1 for n in x.shape[:-3]):
            raise ValueError("select one member, initialization and forecast lead per Hex case")
        signature = self.input_coords()
        for k in signature.dims:
            if k not in x.coords or x.coords[k].dims != (k,):
                raise ValueError(f"expected a one-dimensional {k} coordinate")
        for k in ("lat", "lon", "variable"):
            if not np.array_equal(x.coords[k].values, signature.coords[k].values):
                raise ValueError(f"{k} differs from the bound weather grid or channel order")
        time, lead = x.coords["time"].values, x.coords["lead_time"].values
        if time.dtype.kind != "M" or lead.dtype.kind != "m" or time[0]+lead[0] != valid:
            raise ValueError(f"time plus lead_time must equal the bound UTC valid time {valid}")

    def output_coords(self, x):
        """Check clock and coordinates before loading any atmospheric values."""
        from earth2studio.utils import coord_array_like
        self._check(x, self.origin)
        return coord_array_like(x, {"lead_time": x.coords["lead_time"].values + self.duration})

    def forward(self, x, *, parent=None, driving=(), **kwargs):
        """Map an input analysis or AI forecast, advance Hex and return a labelled field.

        For lateral forcing, supply a sequence of DataArrays covering this
        window. Their valid times fix the boundary interpolation clock.
        """
        from earth2studio.utils import from_torch
        if set(kwargs) & {"steps", "start_step", "member", "channels", "boundaries", "return_heating"}:
            raise ValueError("use the bound window duration, one member and labelled driving fields")
        signature = self.output_coords(x)
        if parent is None and (self.hex.layer is not None or self.channels.carry):
            raise ValueError("provide the parent prediction at the output time")

        def values(a, when):
            self._check(a, when)
            if a.dims != x.dims or any(not a[k].equals(x[k]) for k in x.dims[:-5]):
                raise ValueError("the parent and driving fields must use the input member coordinates")
            tensor, _ = a.e2s.to_torch()
            return tensor.to(self.mapping.mesh.lat.device).reshape(1, *a.shape[-4:])

        source = values(x, self.origin)
        outside = None if parent is None else values(parent, self.origin + self.duration)
        boundaries = []
        for frame in driving:
            valid = frame.coords["time"].values[0] + frame.coords["lead_time"].values[0]
            boundaries.append((float((valid - self.origin) / np.timedelta64(1, "s")), values(frame, valid)))
        out = self.hex.weather_step(self.mapping, source, channels=self.channels,
                                    parent=outside, driving=boundaries, **kwargs)
        return from_torch(out.reshape(signature.shape), signature, backend="torch")
