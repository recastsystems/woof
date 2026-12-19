"""The state a PyTorch forecast model hands WOOF-RDA, described as data.

One valid time is one dictionary of torch tensors keyed by long field names (the ERA5 names the WeatherNext 2 feature
extractor uses): fields on pressure levels are ``[B, L, Y, X]``, surface fields ``[B, Y, X]``, static fields ``[Y, X]``
(passed separately). Latitudes run south to north, longitudes east from 0 with no duplicate 360. The grid (latitude
and longitude vectors), the level list and the time step are metadata beside the dictionary, outside the autograd
graph. RDA's observation operators build their interpolation tables from that metadata, so a new grid or model is new
rows of numbers, not new code.

The keys a model's ``step`` returns are the controlled keys of 4D-Var (the window-start state); static fields and
clock forcings are never controlled. ``ROLES`` names which keys RDA's operators read; ``INCREMENTS`` names how an
increment from RDA's balanced background error model reaches each controlled key.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

#: The roles RDA's global observation operators read, and the long names that carry them.
ROLES: Dict[str, str] = {
    "T": "temperature",                       # K, on pressure levels
    "u": "u_component_of_wind",               # m s-1, eastward, on pressure levels
    "v": "v_component_of_wind",               # m s-1, northward, on pressure levels
    "qv": "specific_humidity",                # kg kg-1, on pressure levels
    "z": "geopotential",                      # m2 s-2, on pressure levels
    "t2m": "2m_temperature",                  # K
    "u10": "10m_u_component_of_wind",         # m s-1
    "v10": "10m_v_component_of_wind",         # m s-1
    "mslp": "mean_sea_level_pressure",        # Pa
    "z_sfc": "geopotential_at_surface",       # m2 s-2, static
}

#: Units of the long names (SI, as the WeatherNext 2 extractor's physical fields).
UNITS: Dict[str, str] = {
    "temperature": "K",
    "geopotential": "m2 s-2",
    "u_component_of_wind": "m s-1",
    "v_component_of_wind": "m s-1",
    "vertical_velocity": "Pa s-1",
    "specific_humidity": "kg kg-1",
    "2m_temperature": "K",
    "mean_sea_level_pressure": "Pa",
    "10m_u_component_of_wind": "m s-1",
    "10m_v_component_of_wind": "m s-1",
    "100m_u_component_of_wind": "m s-1",
    "100m_v_component_of_wind": "m s-1",
    "sea_surface_temperature": "K",
    "geopotential_at_surface": "m2 s-2",
    "land_sea_mask": "1",
    "total_precipitation_6hr": "m",
}

#: How an increment of the balanced B (u, v, T, qv on the levels, p_sfc) reaches each controlled key. "level:X" is
#: the B's X on the levels; "lowest:X" is X on the level of highest pressure (near-surface fields follow it);
#: "mslp" is the B's surface-pressure increment; "hydrostatic" is geopotential from the T and qv increments and the
#: sea-level pressure increment, integrated upward with the background's virtual temperature. Keys not named here
#: (vertical velocity, sea-surface temperature) are not changed by the analysis.
INCREMENTS: Dict[str, str] = {
    "temperature": "level:T",
    "u_component_of_wind": "level:u",
    "v_component_of_wind": "level:v",
    "specific_humidity": "level:qv",
    "geopotential": "hydrostatic",
    "mean_sea_level_pressure": "mslp",
    "2m_temperature": "lowest:T",
    "10m_u_component_of_wind": "lowest:u",
    "10m_v_component_of_wind": "lowest:v",
    "100m_u_component_of_wind": "lowest:u",
    "100m_v_component_of_wind": "lowest:v",
}


@dataclass(frozen=True)
class StateSchema:
    """Keys, levels, grid and time step of one model's state."""

    level_keys: Tuple[str, ...]
    surface_keys: Tuple[str, ...]
    static_keys: Tuple[str, ...]
    levels_hpa: Tuple[float, ...]
    lat_deg: np.ndarray = field(compare=False, repr=False)
    lon_deg: np.ndarray = field(compare=False, repr=False)
    time_step_s: int = 21600
    roles: Mapping[str, str] = field(default_factory=lambda: dict(ROLES), compare=False)

    @property
    def dynamic_keys(self) -> Tuple[str, ...]:
        """The controlled keys: what ``step`` returns."""
        return tuple(self.level_keys) + tuple(self.surface_keys)

    @property
    def shape(self) -> Tuple[int, int]:
        return int(np.asarray(self.lat_deg).size), int(np.asarray(self.lon_deg).size)

    @property
    def n_levels(self) -> int:
        return len(self.levels_hpa)

    def key(self, role: str) -> Optional[str]:
        """The long name that carries a role, or None when this model has no such field."""
        name = self.roles.get(role)
        if name is None:
            return None
        if name in self.dynamic_keys or name in self.static_keys:
            return name
        return None

    def check(self) -> None:
        lat = np.asarray(self.lat_deg, dtype=np.float64)
        lon = np.asarray(self.lon_deg, dtype=np.float64)
        if lat.ndim != 1 or lon.ndim != 1 or lat.size < 2 or lon.size < 2:
            raise ValueError("the grid's latitudes and longitudes are two 1-D vectors")
        if not np.all(np.diff(lat) > 0):
            raise ValueError("latitudes run south to north")
        if not (np.all(np.diff(lon) > 0) and lon[0] >= 0.0 and lon[-1] < 360.0):
            raise ValueError("longitudes run east from 0 with no duplicate 360")
        for role in ("T", "u", "v"):
            if self.key(role) is None or self.key(role) not in self.level_keys:
                raise ValueError(f"the model has no {self.roles.get(role)!r} on levels: RDA's upper-air operators need it")

    def check_state(self, state: Mapping[str, Any], *, batch: int = 1) -> None:
        ny, nx = self.shape
        for k in self.level_keys:
            if tuple(state[k].shape) != (batch, self.n_levels, ny, nx):
                raise ValueError(f"{k!r} has shape {tuple(state[k].shape)}, expected {(batch, self.n_levels, ny, nx)}")
        for k in self.surface_keys:
            if tuple(state[k].shape) != (batch, ny, nx):
                raise ValueError(f"{k!r} has shape {tuple(state[k].shape)}, expected {(batch, ny, nx)}")

    def to_json(self) -> Dict[str, Any]:
        ny, nx = self.shape
        lat = np.asarray(self.lat_deg)
        lon = np.asarray(self.lon_deg)
        return {
            "level_keys": list(self.level_keys),
            "surface_keys": list(self.surface_keys),
            "static_keys": list(self.static_keys),
            "levels_hpa": [float(p) for p in self.levels_hpa],
            "grid": {"n_lat": ny, "n_lon": nx, "lat_first": float(lat[0]), "lat_last": float(lat[-1]),
                     "lon_first": float(lon[0]), "lon_last": float(lon[-1])},
            "time_step_s": int(self.time_step_s),
            "units": {k: UNITS.get(k, "") for k in tuple(self.dynamic_keys) + tuple(self.static_keys)},
        }


def regular_grid(n_lat: int, n_lon: int) -> Tuple[np.ndarray, np.ndarray]:
    """Latitudes -90..90 inclusive and longitudes east from 0, as the WeatherNext 2 grids."""
    return np.linspace(-90.0, 90.0, int(n_lat)), np.arange(int(n_lon), dtype=np.float64) * (360.0 / int(n_lon))


def load_model_table() -> Dict[str, Any]:
    """The table of models the ``torch-4dvar`` door knows by name (``model_table.json``)."""
    text = resources.files("woof_rda.torch_model").joinpath("model_table.json").read_text(encoding="utf-8")
    return json.loads(text)


def model_row(name: str) -> Dict[str, Any]:
    rows = load_model_table()["rows"]
    if name in rows:
        return dict(rows[name], name=name)
    short = {r.get("short"): k for k, r in rows.items() if r.get("short")}
    if name in short:
        return dict(rows[short[name]], name=short[name])
    raise KeyError(f"model {name!r} is not in the table; known: {', '.join(sorted(rows))}")


def dynamic_keys_from_layout(input_variables: Sequence[str], target_variables: Sequence[str],
                             static_variables: Sequence[str], forcing_variables: Sequence[str],
                             global_variables: Sequence[str], atmospheric_variables: Sequence[str]
                             ) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """(level keys, surface keys) of a model from its channel layout: the inputs it also predicts. A model that needs
    a time-varying input it does not predict (other than clock forcings) cannot be rolled forward, and is refused."""
    skip = set(static_variables) | set(forcing_variables) | set(global_variables)
    dyn_in = [v for v in input_variables if v not in skip]
    missing = [v for v in dyn_in if v not in target_variables]
    if missing:
        raise ValueError(f"the model reads {missing} but does not predict them: it cannot be rolled forward here")
    level = tuple(v for v in dyn_in if v in atmospheric_variables)
    surface = tuple(v for v in dyn_in if v not in atmospheric_variables)
    return level, surface
