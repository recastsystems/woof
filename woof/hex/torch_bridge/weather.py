# SPDX-License-Identifier: Apache-2.0
"""Experimental physical weather tensors. No dependency on a model library.

One frame is a mapping of long names to [batch, (pressure_level,), *grid] tensors.
Time, the grid, fixed fields and random draws stay separate. A step takes a frame
and its UTC second and returns the next frame. Pressure coordinates are hPa,
fields are SI. A grid can be a rectangle or a vector of paired points.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
STEP_SECONDS = 6 * 3600
# Long name, units, Anemoi short name, Earth2Studio short name.
UPPER = (
    ("temperature", "K", "t", "t"),
    ("geopotential", "m2 s-2", "z", "z"),
    ("u_component_of_wind", "m s-1", "u", "u"),
    ("v_component_of_wind", "m s-1", "v", "v"),
    ("vertical_velocity", "Pa s-1", "w", "w"),
    ("specific_humidity", "kg kg-1", "q", "q"),
)
SURFACE = (
    ("2m_temperature", "K", "2t", "t2m"),
    ("mean_sea_level_pressure", "Pa", "msl", "msl"),
    ("10m_v_component_of_wind", "m s-1", "10v", "v10m"),
    ("10m_u_component_of_wind", "m s-1", "10u", "u10m"),
    ("sea_surface_temperature", "K", "sst", "sst"),
    ("100m_u_component_of_wind", "m s-1", "100u", "u100m"),
    ("100m_v_component_of_wind", "m s-1", "100v", "v100m"),
    ("surface_pressure", "Pa", "sp", "sp"),
    ("2m_dewpoint_temperature", "K", "2d", "d2m"),
)
T, Z, U, V, OMEGA, Q = (row[0] for row in UPPER)
T2, MSL, V10, U10, SST, U100, V100, PS, TD2 = (row[0] for row in SURFACE)
UNITS = {name: unit for name, unit, *_ in UPPER + SURFACE}


@dataclass(frozen=True)
class WeatherGrid:
    latitude: torch.Tensor
    longitude: torch.Tensor
    levels: tuple = LEVELS
    paired: bool = False

    def __post_init__(self):
        lat, lon = self.latitude, self.longitude
        if lat.ndim != 1 or lon.ndim != 1 or not lat.numel() or not lon.numel():
            raise ValueError("expected nonempty latitude and longitude vectors in degrees")
        if lat.requires_grad or lon.requires_grad or lat.device != lon.device:
            raise ValueError("grid coordinates must be fixed on one device")
        if not (torch.isfinite(lat).all() and torch.isfinite(lon).all() and (lat.abs() <= 90).all()):
            raise ValueError("invalid geographic coordinates")
        if self.paired and lat.shape != lon.shape:
            raise ValueError("paired coordinates need one latitude and longitude per point")
        if not self.paired and (lat.numel() < 2 or lon.numel() < 2 or
                                not ((lat.diff() > 0).all() and (lon.diff() > 0).all())):
            raise ValueError("latitude and longitude must increase, south to north and eastward")
        if not self.paired and lon[-1] - lon[0] >= 360:
            raise ValueError("omit the duplicate longitude at the seam")
        if len(self.levels) < 2 or any(not 0 < a < b for a, b in zip(self.levels, self.levels[1:])):
            raise ValueError("pressure levels must be positive and increase in hPa")

    @classmethod
    def weathernext(cls, degrees=1.0, *, device=None):
        if degrees not in (1.0, 0.25):
            raise ValueError("WeatherNext 2 uses 1 or 0.25 degree spacing")
        return cls(torch.arange(-90., 90. + degrees, degrees, device=device),
                   torch.arange(0., 360., degrees, device=device))

    @property
    def shape(self):
        return (self.latitude.numel(),) if self.paired else (self.latitude.numel(), self.longitude.numel())

    def points(self):
        if self.paired:
            return self.latitude, self.longitude
        return tuple(v.flatten() for v in torch.meshgrid(self.latitude, self.longitude, indexing="ij"))

    def validate(self, frame):
        if not frame:
            raise ValueError("empty weather frame")
        first = next(iter(frame.values()))
        for key, value in frame.items():
            shape = ((len(self.levels),) if key in (T, Z, U, V, OMEGA, Q) else ()) + self.shape
            if (value.ndim != len(shape) + 1 or value.shape[1:] != shape or
                    value.shape[0] != first.shape[0] or not value.is_floating_point() or value.device != first.device):
                raise ValueError(f"{key} must be floating [batch, {shape}] on {first.device}, got {value.shape}")


class Channels:
    """A checkpoint's named channel order. One frame in, one frame out.

    Earth2Studio returns [B,1,C,Y,X], Anemoi [B,1,1,N,C]. The extra axes are
    lead time or time and member. Use cat and select to manage longer histories.
    Grid order for Anemoi can be arbitrary with a paired WeatherGrid.
    Explicitly list extra channels in carry. Unpack omits them, pack
    copies their planes from the supplied forecast at the output time.
    """

    def __init__(self, grid: WeatherGrid, layout: str, names, *, north_first=False, carry=()):
        if layout not in ("anemoi", "earth2studio"):
            raise ValueError("layout must be anemoi or earth2studio")
        if grid.paired and (layout == "earth2studio" or north_first):
            raise ValueError("paired points have explicit order and require the Anemoi point layout")
        self.grid, self.layout, self.names = grid, layout, tuple(names)
        self.north_first = north_first
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("provide a nonempty ordered list of unique variable names")
        col, sep = (2, "_") if layout == "anemoi" else (3, "")
        labels = {row[col]: (row[0], None) for row in SURFACE}
        labels.update({f"{row[col]}{sep}{level}": (row[0], j)
                       for row in UPPER for j, level in enumerate(grid.levels)})
        self.carry = tuple(carry)
        if len(self.carry) != len(set(self.carry)) or not set(self.carry) < set(self.names):
            raise ValueError("carry must be a unique subset of names with at least one active channel")
        unknown = set(self.names) - labels.keys() - set(self.carry)
        if unknown:
            raise ValueError(f"unknown physical channels {sorted(unknown)}")
        self.active = tuple(i for i,n in enumerate(self.names) if n not in self.carry)
        self.spec = [labels[self.names[i]] for i in self.active]
        self.groups = {}
        for i, (k, j) in zip(self.active, self.spec):
            self.groups.setdefault(k, {})[j] = i
        for k, indices in self.groups.items():
            if None not in indices and len(indices) != len(grid.levels):
                raise ValueError(f"incomplete levels for {k}, supply the checkpoint's level list")

    def pack(self, frame: Mapping[str, torch.Tensor], *, parent=None):
        self.grid.validate(frame)
        fields = [frame[k] if j is None else frame[k][:, j] for k, j in self.spec]
        x = torch.stack(fields, 1)
        if self.north_first:
            x = x.flip(-2)
        if self.layout == "anemoi":
            x = x.flatten(2).transpose(1, 2)[:, None, None].contiguous()
            axis = 4
        else:
            x = x[:, None]
            axis = 2
        if not self.carry:
            return x
        shape = list(x.shape)
        shape[axis] = len(self.names)
        if parent is None or tuple(parent.shape) != tuple(shape) or parent.device != x.device or parent.dtype != x.dtype:
            raise ValueError(f"carried channels need a matching parent forecast of shape {tuple(shape)}")
        return parent.index_copy(axis,torch.as_tensor(self.active,device=x.device),x)

    def unpack(self, tensor):
        b, c = tensor.shape[0], len(self.names)
        if self.layout == "anemoi":
            import math
            expected = (b, 1, 1, math.prod(self.grid.shape), c)
            if tuple(tensor.shape) != expected:
                raise ValueError(f"select one time and member, expected {expected}")
            x = tensor[:, 0, 0].transpose(1, 2).reshape(b, c, *self.grid.shape)
        else:
            expected = (b, 1, c, *self.grid.shape)
            if tuple(tensor.shape) != expected:
                raise ValueError(f"select one lead, expected {expected}")
            x = tensor[:, 0]
        if self.north_first:
            x = x.flip(-2)
        return {k: x[:, idx[None]] if None in idx else torch.stack([x[:, idx[j]] for j in range(len(idx))], 1)
                for k, idx in self.groups.items()}


def decode_prediction(extractor, prediction, history):
    """Decode a raw WeatherNext 2 output without detaching the learned residual.

    The inference postprocessor in Transformers 5.26.0 detaches prediction.
    Read the checkpoint's own target order, units, scale and missing-value mask.
    """
    parts = tuple(extractor.target_channel_layout)
    if prediction.ndim != 4 or prediction.shape[1] != sum(p[2] for p in parts):
        raise ValueError("prediction must be [batch, target channels, latitude, longitude]")
    result = {}
    for (name, _, levels), raw in zip(parts, prediction.float().split([p[2] for p in parts], 1)):
        if name in extractor.input_variables and name not in extractor.static_variables:
            last = history[name][:, -1].to(raw)
            scale = torch.as_tensor(extractor.diffs_stddev_by_level.get(name, 1.), device=raw.device,
                                    dtype=raw.dtype).reshape(1, -1, 1, 1)
            value = (last[:, None] if last.ndim == 3 else last) + scale * raw
            if name in extractor.nan_fill_values:
                mask = history[name].isnan().any(1).to(raw.device)
                value = value.masked_fill(mask[:, None] if mask.ndim == 3 else mask, torch.nan)
        else:
            value = extractor.unnormalize(raw, name)
        result[name] = value.squeeze(1) if levels == 1 else value
    return result


class WeatherNextStep(torch.nn.Module):
    """One six-hour step with bound previous frame, static fields and fixed member noise."""

    def __init__(self, model, extractor, previous, static, noise):
        super().__init__()
        self.model, self.extractor = model, extractor
        self.previous, self.static = previous, static
        self.register_buffer("noise", noise, persistent=False)

    def forward(self, state, valid_time):
        e = self.extractor
        batch = self.noise.shape[0]
        time = torch.as_tensor(valid_time, dtype=torch.int64, device="cpu").expand(batch)
        history = dict(self.static)
        dynamic = [n for n in e.input_variables if n not in (*e.static_variables, *e.forcing_variables)]
        for name in dynamic:
            history[name] = torch.stack((self.previous[name], state[name]), 1)
        clocks = [e.compute_forcings(t) for t in (time - STEP_SECONDS, time)]
        for name in e.forcing_variables:
            history[name] = torch.stack([c[name] for c in clocks], 1)
        batch_inputs = e(history, seconds_since_epoch=time + STEP_SECONDS, noise=self.noise,
                         device=self.noise.device)
        forecast = decode_prediction(e, self.model(**batch_inputs).prediction, history)
        return {n: forecast[n] for n in dynamic}
