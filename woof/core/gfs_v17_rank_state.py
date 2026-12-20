"""What each leaf of the gfs_v17 host's checkpoint state is to a rank (suite ``gfs_v17``; experimental, opt-in).

The gfs_v17 host (``woof.core.gfs_v17_host.GfsV17Host`` and the binary32 pool ``gfs_v17_pool_f32.GfsV17HostF32``)
writes its whole pool into the column seam's restart state (``export_state``). When a forecast is split over ranks,
each rank holds its own columns and its own copy of everything else, and the rank driver compares that state across
the ranks at every boundary record: an array with a column axis is assembled into the mesh's, everything else must be
the same words on every rank. So every leaf of the state is one of these, and this module says which:

``COLUMNS``     an array with a column axis: a rank holds its own columns of it;
``RANK_COUNT``  the number of columns of the host itself: each rank's value is its own count, by construction;
``SETTING``     a setting or table of the suite: the template's value, or a value formed only from settings, the
                step length and the start date, so the same words on every rank;
``CLOCK``       formed from the model time alone: the same words on every rank at a boundary;
``WHOLE_MESH``  an array without a column axis that the host forms by reducing over columns: it must be formed
                from the whole mesh's columns (``woof.core.gfs_v17_whole_mesh``), never from a rank's own;
``STRUCTURE``   the payload's own schema: its name, the names of the pool's views.

THE BREAKAGE THIS PREVENTS (two cards at 30 km, 1 Dec 2026): the host state carried five column counts and a drag
coordinate formed from each rank's own columns, and nothing said which leaves may differ between ranks; the rank
driver found them one run at a time, each after every history file had been written. A leaf added to the pool
without a class here fails ``tests/test_gfs_v17_rank_state.py`` on the CPU instead.

:func:`compare_ranks` reads real payloads (one per rank) by these classes; nothing here runs in a forecast.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["COLUMNS", "RANK_COUNT", "SETTING", "CLOCK", "WHOLE_MESH", "STRUCTURE", "RANK_COLUMN_COUNTS",
           "WHOLE_MESH_ARRAYS", "CLOCK_SCALARS", "CLOCK_ARRAYS", "HOST_SET_SETTINGS", "EXTRA_COLUMN_ARRAYS",
           "PAYLOAD", "leaf_class",
           "template_classes", "walk", "compare_ranks"]

DATA = Path(__file__).resolve().parents[1] / "data"

COLUMNS, RANK_COUNT, SETTING, CLOCK, WHOLE_MESH, STRUCTURE = (
    "columns", "rank_count", "setting", "clock", "whole_mesh", "structure")

#: Leaves (paths inside the host's payload) that count the host's own columns: both constructors set them to
#: ``ncol``. A multi-rank boundary record assembles them to the mesh's count, the value one card records.
RANK_COLUMN_COUNTS = (
    "ncol",
    "scalars/horizontal_dimension",
    "scalars/horizontal_loop_extent",
    "scalars/number_of_points_in_x_direction_for_this_MPI_rank",
    "scalars/number_of_x_points_for_current_cubed_sphere_tile",
)

#: Pool arrays without a column axis that ``phase_one`` forms at its first step from the interface pressure of
#: columns (the drag's vertical coordinate; the a coefficient is zero). Formed from the whole mesh's columns.
WHOLE_MESH_ARRAYS = (
    "sigma_pressure_hybrid_coordinate_a_coefficient",
    "sigma_pressure_hybrid_coordinate_b_coefficient",
    "sigma_pressure_hybrid_vertical_coordinate",
)

#: Pool scalars written from the model time (``_clock``, ``_radiation``'s declination and lag, the hourly reset).
CLOCK_SCALARS = (
    "index_of_timestep",
    "forecast_time",
    "forecast_time_on_previous_timestep",
    "forecast_time_in_seconds",
    "flag_for_first_timestep",
    "forecast_utc_hour",
    "forecast_julian_day",
    "number_of_days_in_current_year",
    "equation_of_time",
    "sine_of_solar_declination_angle",
    "cosine_of_solar_declination_angle",
    "flag_reset_maximum_hourly_fields",
)

#: Pool arrays without a column axis written from the model time or the start date (``_clock``).
CLOCK_ARRAYS = (
    "date_and_time_of_forecast_in_united_states_order",
    "date_and_time_at_model_initialization_in_iso_order",
    "date_and_time_at_model_initialization_in_united_states_order",
)

#: Settings the host or a slot writes over the template's value, and what the value is formed from. None reads a
#: column.
HOST_SET_SETTINGS = {
    "vertical_layer_dimension": "the run's layers",
    "vertical_interface_dimension": "the run's layers + 1",
    "vertical_dimension_for_radiation": "the run's layers",
    "timestep_for_physics": "the step length",
    "timestep_for_dynamics": "the step length",
    "number_of_timesteps_between_shortwave_radiation_calls": "the radiation period over the step length",
    "number_of_timesteps_between_longwave_radiation_calls": "the radiation period over the step length",
    "vertically_diffused_tracer_index_of_ozone": "GFS_PBL_generic_pre: the ozone tracer index, a setting",
    "magnitude_of_perturbation_of_vegetation_fraction": "GFS_surface_generic_pre: -999 with land perturbations off",
}

#: Arrays outside the template that the host or a slot holds in the pool under a fixed name; each has a column
#: axis (a slot's work array of another name is classed by its shape, see :func:`leaf_class`).
EXTRA_COLUMN_ARRAYS = (
    "dimensionless_exner_function_at_interface",
    "surface_longwave_emissivity",
    "specific_humidity",
    "air_temperature_on_previous_timestep",
    "specific_humidity_on_previous_timestep",
)

#: The payload's own keys (both schemas; ``surface`` is the binary32 pool's surface buffer, ``ocean_coupled`` the
#: coupled ocean's mark). ``scalars`` and ``arrays`` are the pool, classed leaf by leaf below.
PAYLOAD = {
    "schema": STRUCTURE,
    "ncol": RANK_COUNT,
    "nlev": SETTING,
    "dt": SETTING,
    "kdt": CLOCK,
    "radiation_ran": CLOCK,
    "olr": COLUMNS,          # None until the first radiation step, on every rank alike
    "surface": COLUMNS,
    "views": STRUCTURE,
    "ocean_coupled": SETTING,
}

_TEMPLATE = None


def _template() -> dict:
    global _TEMPLATE
    if _TEMPLATE is None:
        _TEMPLATE = json.loads((DATA / "gfs_v17_pool_template.json").read_text())
    return _TEMPLATE


def template_classes() -> dict:
    """``{payload path: class}`` of every leaf the pool template gives the host: its settings and its arrays."""
    t = _template()
    out = {}
    for name in t["scalars"]:
        out[f"scalars/{name}"] = leaf_class(f"scalars/{name}")
    for name in t["arrays"]:
        out[f"arrays/{name}"] = leaf_class(f"arrays/{name}")
    return out


def leaf_class(path: str, value=None, ncol=None):
    """The class of the payload leaf at ``path`` ("ncol", "scalars/<name>", "arrays/<name>", "views/<i>"), or None
    when nothing declares it. An array the template does not know is ``COLUMNS`` only when ``value`` has an axis of
    ``ncol`` columns (a slot's own work array in the pool)."""
    head, _, name = path.partition("/")
    if not name:
        return PAYLOAD.get(head)
    if head == "views":
        return STRUCTURE
    t = _template()
    if head == "scalars":
        if path in RANK_COLUMN_COUNTS:
            return RANK_COUNT
        if name in CLOCK_SCALARS:
            return CLOCK
        if name in t["scalars"] or name in HOST_SET_SETTINGS:
            return SETTING
        return None
    if head == "arrays":
        if name in WHOLE_MESH_ARRAYS:
            return WHOLE_MESH
        if name in CLOCK_ARRAYS:
            return CLOCK
        spec = t["arrays"].get(name)
        if spec is not None:
            return COLUMNS if "col" in spec[0] else SETTING
        if name in EXTRA_COLUMN_ARRAYS:
            return COLUMNS
        shape = getattr(value, "shape", None)
        if shape is not None and ncol is not None and int(ncol) in tuple(int(n) for n in shape):
            return COLUMNS
        return None
    return None


def walk(payload) -> dict:
    """``{path: leaf}`` of a payload: mappings and sequences opened, arrays and scalars kept."""
    out = {}

    def go(prefix, item):
        if isinstance(item, dict):
            for key in sorted(item):
                go(f"{prefix}/{key}" if prefix else str(key), item[key])
        elif isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                go(f"{prefix}/{index}", child)
        else:
            out[prefix] = item
    go("", payload)
    return out


def _same(a, b) -> bool:
    if hasattr(a, "shape") or hasattr(b, "shape"):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    return type(a) is type(b) and repr(a) == repr(b)


def compare_ranks(payloads, columns) -> list:
    """Read one payload per rank (``export_state``'s, arrays as NumPy) by the declared classes; ``columns`` is each
    rank's column count. Returns the problems, each ``(path, what)``: a leaf nothing declares, a count that is not
    the rank's columns, a column array without the rank's column axis, and every other leaf that is not the same
    words on every rank (the leaves a multi-rank boundary record stops at)."""
    payloads = [walk(p) for p in payloads]
    columns = [int(n) for n in columns]
    if len(payloads) != len(columns):
        raise ValueError("one column count per payload")
    problems = []
    for path in sorted(set().union(*payloads)):
        missing = [rank for rank, p in enumerate(payloads) if path not in p]
        if missing:
            problems.append((path, f"absent on rank(s) {missing}"))
            continue
        values = [p[path] for p in payloads]
        kind = leaf_class(path, values[0], columns[0])
        if kind is None:
            problems.append((path, "no declared class"))
        elif kind == RANK_COUNT:
            for rank, (value, n) in enumerate(zip(values, columns)):
                if isinstance(value, bool) or not isinstance(value, int) or value != n:
                    problems.append((path, f"rank {rank} holds {value!r}, not its {n} columns"))
        elif kind == COLUMNS and all(value is None for value in values):
            pass                              # not written yet (olr before the first radiation step), on every rank
        elif kind == COLUMNS:
            for rank, (value, n) in enumerate(zip(values, columns)):
                if n not in tuple(int(m) for m in getattr(value, "shape", ())):
                    problems.append((path, f"rank {rank}: no axis of its {n} columns "
                                           f"({getattr(value, 'shape', type(value).__name__)})"))
        elif any(not _same(values[0], value) for value in values[1:]):
            problems.append((path, f"{kind}: not the same words on every rank"))
    return problems
