"""Small generated WRF inputs shared by public suites and private campaigns.

These fixtures must ship independently of the excluded campaign harness: the
public scalar-boundary and supplied-physics suites both construct them.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import netCDF4
import numpy as np


def _variable(dataset, name, dimensions, values, *, compressed=False,
              dtype="f4"):
    options = {"zlib": True, "complevel": 1} if compressed else {}
    variable = dataset.createVariable(name, dtype, dimensions, **options)
    variable[...] = np.asarray(values, dtype=dtype)
    return variable


def _small_wrfinput(path: Path, *, nz: int = 2, ny: int = 4, nx: int = 5,
                    moisture_names=("QVAPOR",)) -> None:
    with netCDF4.Dataset(path, "w") as dataset:
        for name, size in (
                ("Time", 1), ("bottom_top", nz),
                ("bottom_top_stag", nz + 1), ("south_north", ny),
                ("south_north_stag", ny + 1), ("west_east", nx),
                ("west_east_stag", nx + 1)):
            dataset.createDimension(name, size)
        mass = ("Time", "bottom_top", "south_north", "west_east")
        _variable(dataset, "U", ("Time", "bottom_top", "south_north",
                                  "west_east_stag"), 1.0)
        _variable(dataset, "V", ("Time", "bottom_top", "south_north_stag",
                                  "west_east"), 2.0)
        _variable(dataset, "W", ("Time", "bottom_top_stag", "south_north",
                                  "west_east"), 3.0)
        t = np.arange(nz * ny * nx, dtype=np.float32).reshape(1, nz, ny, nx)
        _variable(dataset, "T", mass, t)
        _variable(dataset, "T_INIT", mass, np.float32(300.0))
        _variable(dataset, "PH", ("Time", "bottom_top_stag", "south_north",
                                   "west_east"), 4.0)
        _variable(dataset, "PHB", ("Time", "bottom_top_stag", "south_north",
                                    "west_east"), 5.0)
        _variable(dataset, "MU", ("Time", "south_north", "west_east"), 6.0)
        _variable(dataset, "MUB", ("Time", "south_north", "west_east"), 7.0)
        for index, name in enumerate(moisture_names):
            _variable(dataset, name, mass, 0.001 * (index + 1))


def _real_shaped_d01_wrfinput(path: Path) -> None:
    """Minimal mapped fixture with the registered d01 WRF geometry."""
    nz, ny, nx = 49, 200, 250
    with netCDF4.Dataset(path, "w") as dataset:
        for name, size in (
                ("Time", 1), ("bottom_top", nz),
                ("bottom_top_stag", nz + 1), ("south_north", ny),
                ("south_north_stag", ny + 1), ("west_east", nx),
                ("west_east_stag", nx + 1)):
            dataset.createDimension(name, size)
        mass = ("Time", "bottom_top", "south_north", "west_east")
        for name, dims, value in (
                ("U", ("Time", "bottom_top", "south_north",
                       "west_east_stag"), 1.0),
                ("V", ("Time", "bottom_top", "south_north_stag",
                       "west_east"), 2.0),
                ("W", ("Time", "bottom_top_stag", "south_north",
                       "west_east"), 3.0),
                ("T", mass, 1.0), ("T_INIT", mass, 300.0),
                ("PH", ("Time", "bottom_top_stag", "south_north",
                        "west_east"), 4.0),
                ("PHB", ("Time", "bottom_top_stag", "south_north",
                         "west_east"), 5.0),
                ("MU", ("Time", "south_north", "west_east"), 6.0),
                ("MUB", ("Time", "south_north", "west_east"), 7.0),
                ("QVAPOR", mass, 0.001),
                ("C1H", ("Time", "bottom_top"), 1.0),
                ("C2H", ("Time", "bottom_top"), 0.0),
                ("C1F", ("Time", "bottom_top_stag"), 1.0),
                ("C2F", ("Time", "bottom_top_stag"), 0.0),
                ("MAPFAC_M", ("Time", "south_north", "west_east"), 1.0),
                ("MAPFAC_U", ("Time", "south_north", "west_east_stag"),
                 2.0),
                ("MAPFAC_V", ("Time", "south_north_stag", "west_east"),
                 4.0)):
            _variable(dataset, name, dims, value, compressed=True)


def _small_wrfbdy(path: Path, *, omit: str | None = None,
                  records: int = 2, cadence_seconds: int = 21600,
                  include_nextbdytime: bool = False) -> None:
    with netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("Time", records)
        dataset.createDimension("DateStrLen", 19)
        dataset.createDimension("south_north", 200)
        dataset.createDimension("south_north_stag", 201)
        dataset.createDimension("west_east", 250)
        dataset.createDimension("west_east_stag", 251)
        dataset.createDimension("bottom_top", 49)
        dataset.createDimension("bottom_top_stag", 50)
        dataset.createDimension("bdy_width", 5)
        times = dataset.createVariable("Times", "S1", ("Time", "DateStrLen"))
        origin = datetime(1974, 4, 3, 12)
        time_values = tuple(
            origin + timedelta(seconds=index * cadence_seconds)
            for index in range(records))
        for index, value in enumerate(time_values):
            text = value.strftime("%Y-%m-%d_%H:%M:%S")
            times[index] = np.frombuffer(text.encode("ascii"), dtype="S1")
        if include_nextbdytime:
            next_name = (
                "md___nextbdytimee_x_t_d_o_m_a_i_n_m_e_t_a_data_")
            next_times = dataset.createVariable(
                next_name, "S1", ("Time", "DateStrLen"))
            for index, value in enumerate(time_values):
                text = (value + timedelta(seconds=cadence_seconds)).strftime(
                    "%Y-%m-%d_%H:%M:%S")
                next_times[index] = np.frombuffer(
                    text.encode("ascii"), dtype="S1")
        fields = {
            "U": ("bottom_top", "south_north", "west_east_stag", 6.5),
            "V": ("bottom_top", "south_north_stag", "west_east", 6.5),
            "T": ("bottom_top", "south_north", "west_east", 13.0),
            "PH": ("bottom_top_stag", "south_north", "west_east", 52.0),
            "MU": (None, "south_north", "west_east", 6.0),
            "QVAPOR": ("bottom_top", "south_north", "west_east", 0.013),
        }
        for field, (zdim, ydim, xdim, coupled_value) in fields.items():
            for suffix, side_dim in (
                    ("XS", ydim), ("XE", ydim),
                    ("YS", xdim), ("YE", xdim)):
                dims = (["Time", "bdy_width"]
                        + ([] if zdim is None else [zdim]) + [side_dim])
                for infix, value in (("B", 1.0), ("BT", 0.01)):
                    name = f"{field}_{infix}{suffix}"
                    if name != omit:
                        _variable(
                            dataset, name, tuple(dims),
                            coupled_value if infix == "B" else 0.0,
                            compressed=True)
