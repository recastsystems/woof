"""CAM column ABI and allocation shapes, importable without CUDA."""
from functools import lru_cache
import json
from pathlib import Path


DEFAULT_WORKERS = 8192
BLOCK_THREADS = 32
CAM_FIELDS_2D = ('swcf','lwcf','coszr')
CAM_FIELDS_3D = ('cemiss','taucldc','taucldi','rthratenlwc','rthratenswc')
RETAINED_FIELDS = frozenset({"abstot_3d", "absnxt_3d", "emstot_3d"})

# The widest local frame of the image cam3_launch compiles for one depth and
# stream pair, ``(CAM_LEVELS, CAM_LONGWAVE_MODE, CAM_SHORTWAVE_MODE)`` with a
# mode 1 on and 2 off, over every kernel in it and over the measured compile
# platforms and both numerics modes (cam_frame_readings.py).  The 2026-11-01
# readings (1,904-2,064 B at 32, 34 and 49 levels, NVRTC 13.4.59) were of the
# source before CAM's column arrays moved into the generated ABI; that source
# compiles 9,776-14,720 B (sm_120, NVRTC 13.4.92) and the table follows it.
# A pair absent from it is priced at :func:`local_frame_bound`.
from woof.core.cam_frame_readings import CAM_FRAME_READINGS as MEASURED_LOCAL_FRAME_BYTES


@lru_cache(maxsize=1)
def layout():
    root = Path(__file__).parent
    column = json.loads((root / "kernels/cam3_emissivity.json").read_text())["camrad"]
    state = json.loads((root.parent / "data/cam3/state-layout.json").read_text())
    return column, max(field["offset"] + field["bytes"] for field in state)


def expression_count(expression, nz):
    return eval(expression, {"__builtins__": {}}, {"CAM_LEVELS": int(nz)})


@lru_cache(maxsize=None)
def column_parameters(nz):
    """Immutable ABI names, scalar types and widths for one model depth."""
    return tuple((field['name'], field['dtype'], expression_count(
        field.get('count_expression', str(field['count'])), nz))
        for field in layout()[0]['parameters'])


def local_frame_bound(nz):
    """Conservative sum of automatic arrays and scalar/ABI overhead.

    The emitter records this expression beside the workspace contract. It
    includes mutually exclusive branches within a frame and every device
    call path, including the independent absorption rows.
    """
    return 16384 + max(expression_count(value,nz) for value in
                       layout()[0]['local_frame_bound_expressions'])


def cam_mode_pairs(run):
    """The ``(CAM_LONGWAVE_MODE, CAM_SHORTWAVE_MODE)`` images a domain compiles.

    woof.core.radiation_composition builds one CAM engine for both streams
    when both select CAM (3) and one per stream otherwise.
    """
    from woof.config import radiation_scheme_ids
    lw, sw = radiation_scheme_ids(run)
    if lw == 3 and sw == 3:
        return ((1, 1),)
    return tuple(pair for pair, on in (((1, 2), lw == 3), ((2, 1), sw == 3)) if on)


def measured_local_frame(nz, pair):
    """The measured frame of one depth and stream pair, or ``None``."""
    return MEASURED_LOCAL_FRAME_BYTES.get((int(nz), *map(int, pair)))


def cam_priced_frame(nz, pair, assumed_bound):
    """The frame the estimate charges: the reading, else the source bound."""
    frame = measured_local_frame(nz, pair)
    if frame is not None:
        return frame
    return max(int(assumed_bound), local_frame_bound(nz))


def worker_count(ncol, limit=DEFAULT_WORKERS):
    """Warp-rounded workers that spread the columns over equal rounds.

    Each worker walks columns serially, so the call costs the number of
    rounds a worker makes.  Spreading those rounds evenly keeps that count
    at its minimum for ``limit`` and allocates no worker whose last round
    would idle (50,451 columns: 7,232 workers, not 8,192, same 7 rounds).
    """
    if int(ncol) < 1 or int(limit) < 1:
        raise ValueError("CAM needs a positive column count and worker limit")
    ncol = int(ncol)
    cap = min(ncol, int(limit))
    rounds = -(-ncol // cap)
    return ((-(-ncol // rounds) + BLOCK_THREADS - 1) // BLOCK_THREADS) * BLOCK_THREADS


def allocation_shapes(nz, ny, nx, limit=DEFAULT_WORKERS):
    """Resident storage and a conservative bound for simultaneous packing.

    Kernel arguments, prior retained arrays, and packed inputs coexist.
    Preflight accounts for device frames separately. Its compiler readings
    cover the depths and stream pairs in MEASURED_LOCAL_FRAME_BYTES; other
    CAM_LEVELS specializations are priced at the source bound.
    """
    meta, state_bytes = layout()
    ncol = int(ny) * int(nx)
    rows = {
        "cam3/state": ("physics", (state_bytes,), 1),
        "cam3/ozone": ("physics", (ncol, 59*13), 4),
        "cam3/workspace": ("transient", (worker_count(ncol, limit),
            expression_count(meta["workspace_expression"], nz)), 1),
        "cam3/absorption_workspace": ("transient", (worker_count(ncol, limit)*(int(nz)+1),
            expression_count(meta["absorption_workspace_expression"], nz)), 1),
        "cam3/absorption_operands": ("transient", (worker_count(ncol, limit),41), 8),
        "cam3/absorption_results": ("transient", (worker_count(ncol, limit),
            (int(nz)+1)**2+int(nz)*4+int(nz)+1), 8),
    }
    widths = {"float": 4, "double": 8, "int": 4}
    for field in meta["parameters"]:
        shape = (ncol, expression_count(field.get("count_expression", str(field["count"])), nz))
        rows["cam3/argument/" + field["name"]] = ("transient", shape, widths[field["dtype"]])
        if field["name"] in RETAINED_FIELDS:
            rows["cam3/retained/" + field["name"]] = ("physics", shape, 4)
    rows.update({
        "cam3/mass_packing": ("transient", (24, ncol, nz), 4),
        "cam3/interface_packing": ("transient", (ncol, nz+1), 4),
        "cam3/surface_packing": ("transient", (12, ncol), 4),
        "cam3/aerosol_packing": ("physics", (2, ncol, 29*13), 4),
        "cam3/aerosol_pressure": ("physics", (ncol,), 4),
        "cam3/table_packing": ("physics", (ncol, 59+29), 4),
        "cam3/gas_packing": ("transient", (ncol, 5), 8),
    })
    return rows
