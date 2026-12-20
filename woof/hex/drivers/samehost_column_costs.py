"""Forecast-start work estimates for the experimental same-host partitioner."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ..netcdf_lock import NETCDF

TEMPO_START = "tempo-start"
_TEMPO_START_VERSION = 1
_MASS_THRESHOLD = 1e-12  # TEMPO R1, kg/kg
_CONDENSATE = ("qc", "qi", "qr", "qs", "qg", "qh")
_CELL_LEVEL_DIMS = {"nCells", "nVertLevels"}
_ICE_VAPOR_PRESSURE = (
    0.609868993e03, 0.499320233e02, 0.184672631e01, 0.402737184e-1,
    0.565392987e-3, 0.521693933e-5, 0.307839583e-7, 0.105785160e-9, 0.161444444e-12,
)


def _cell_levels(field, cells: slice) -> np.ndarray:
    # Like the forecast init reader, take its first record and accept either
    # cell-level order. Slice the entity axis before conversion to float64.
    dimensions = [name for name in field.dimensions if name != "Time"]
    if len(dimensions) != 2 or set(dimensions) != _CELL_LEVEL_DIMS:
        raise ValueError(f"TEMPO start costs need {field.name} on nCells and nVertLevels")
    selection = tuple(0 if name == "Time" else cells if name == "nCells" else slice(None)
                      for name in field.dimensions)
    values = field[selection]
    if np.ma.is_masked(values) or not np.isfinite(values).all():
        raise ValueError(f"TEMPO start costs need finite {field.name} values")
    values = np.asarray(values, dtype=np.float64)
    return values if dimensions[0] == "nCells" else values.T


def _supersaturation(pressure: np.ndarray, theta: np.ndarray, qv: np.ndarray) -> np.ndarray:
    from woof.hex.initialization import saturation_mixing_ratio_liquid

    if np.any(pressure <= 0) or np.any(theta <= 0):
        raise ValueError("TEMPO start costs need positive pressure and potential temperature")
    t = theta * (pressure / 100_000.0) ** (287.0 / 1004.5)
    # TEMPO thermo_vars uses the water curve above freezing and its ice
    # polynomial below it. The start-state estimate uses the saved pressure.
    ice = t <= 273.15
    saturation = np.empty_like(t)
    saturation[~ice] = saturation_mixing_ratio_liquid(pressure[~ice], t[~ice])
    cold_p = pressure[ice]
    vapor_pressure = np.polynomial.polynomial.polyval(np.maximum(-80.0, t[ice] - 273.16),
                                                     _ICE_VAPOR_PRESSURE)
    vapor_pressure = np.minimum(vapor_pressure, 0.15 * cold_p)
    saturation[ice] = 0.622 * vapor_pressure / (cold_p - vapor_pressure)
    return qv > saturation


def tempo_start_costs(grid: Path, init: Path) -> np.ndarray:
    """One relative TEMPO work estimate per grid cell, from the first init record."""
    from netCDF4 import Dataset

    with NETCDF, Dataset(grid) as mesh, Dataset(init) as state:
        grid_ids = mesh.variables.get("indexToCellID")
        state_ids = state.variables.get("indexToCellID")
        order_error = "TEMPO start costs need identical indexToCellID order in the grid and init"
        if any(field is None or field.dimensions != ("nCells",) for field in (grid_ids, state_ids)):
            raise ValueError(order_error)
        grid_order, state_order = grid_ids[:], state_ids[:]
        if any(np.ma.is_masked(order) for order in (grid_order, state_order)) or not np.array_equal(grid_order, state_order):
            raise ValueError(order_error)
        cells = len(state_order)
        levels = state.dimensions.get("nVertLevels")
        time = state.dimensions.get("Time")
        if not cells or levels is None or not len(levels) or (time is not None and not len(time)):
            raise ValueError("TEMPO start costs need a nonempty initialized cell and level record")
        n_levels = len(levels)
        names = state.variables
        pressure_fields = ("pressure",) if "pressure" in names else ("pressure_base", "pressure_p")
        theta_field = "theta" if "theta" in names else "theta_m"
        condensate = [name for name in _CONDENSATE if name in names]
        for name in (*pressure_fields, theta_field, "qv"):
            if name not in names:
                raise ValueError(f"TEMPO start costs need {name} in the init")
        result = np.empty(cells, dtype=np.int32)
        for begin in range(0, cells, 16_384):
            block = slice(begin, min(begin + 16_384, cells))
            pressure = sum(_cell_levels(names[name], block) for name in pressure_fields)
            theta = _cell_levels(names[theta_field], block)
            qv = _cell_levels(names["qv"], block)
            if theta_field == "theta_m":
                theta /= 1.0 + (461.6 / 287.0) * qv
            active = _supersaturation(pressure, theta, qv)
            wet_levels = np.zeros(active.shape, dtype=bool)
            for name in condensate:
                wet_levels |= _cell_levels(names[name], block) > _MASS_THRESHOLD
            active |= wet_levels
            # Phase B/C and the microphysics tail are gated on the whole
            # column. Extra species processes also run on the wet levels.
            result[block] = (n_levels * (1 + 4 * active.any(axis=1))
                             + wet_levels.sum(axis=1))
    return result


def cached_tempo_start_costs(grid: Path, init: Path, output_dir: Path) -> Path:
    """Atomically cache the estimate for this exact pair of inputs and model version."""
    from woof.hex.file_digest import sha256_file
    from woof.hex.static_cache import _lock

    grid = Path(grid).resolve(strict=True)
    init = Path(init).resolve(strict=True)
    grid_digest = sha256_file(grid)
    init_digest = sha256_file(init)
    root = (Path(output_dir) / "column-costs" / f"{TEMPO_START}-v{_TEMPO_START_VERSION}"
            / grid_digest / init_digest)
    target = root / "work.npy"
    with _lock(root / ".build.lock"):
        if not target.is_file():
            costs = tempo_start_costs(grid, init)
            if sha256_file(grid) != grid_digest or sha256_file(init) != init_digest:
                raise ValueError("the grid or init changed while TEMPO start costs were read")
            with TemporaryDirectory(prefix=".write-", dir=root) as scratch:
                temporary = Path(scratch) / target.name
                np.save(temporary, costs, allow_pickle=False)
                temporary.replace(target)
    return target
