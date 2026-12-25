"""The run's time step against its mesh and against the wind its start holds.

THE BREAKAGE THIS PREVENTS (review of 20 Dec 2026, items 674 and 679): the MPAS suite route returned before the mesh
bind, the only caller of :mod:`woof.hex.timestep_admission`, so ``--dt 2000`` on the 120 km globe (the mesh's rule gives
720 s) and a namelist's 720 s on a 3 km region were both accepted, took the card and went on to an integration that
cannot hold; ``--max-wind`` was read on the other route only.

Two limits are asked, both from the mesh's own ``dcEdge``:

* the acoustic one (``woof.hex.timestep_admission.damped_acoustic_limit``) refuses every step above it;
* the advective one is an estimate at an assumed wind (125 m/s, or ``--max-wind``).  Over it, the start is read: a step
  the user named is refused when the wind the start already holds is over the limit on some edge, and refused when the
  wind is the user's own ``--max-wind``.  A default step, NOAA's deck step included, is never refused on this estimate.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

#: Edges of the start's wind read at a time (the whole field of a 10-million-cell start is several GB).
EDGE_BLOCK = 2_000_000


def start_courant(init: Any, dt_seconds: float, dc_edge_m: np.ndarray) -> dict[str, Any] | None:
    """The largest ``|u| dt / dcEdge`` the start holds: ``{"courant", "wind_m_s", "dc_edge_m", "level", "edge"}``.

    ``u`` is the start's wind along each edge's normal.  None when the file has no wind on this mesh's edges."""
    if init is None or not Path(init).is_file():
        return None
    from netCDF4 import Dataset
    from .netcdf_lock import NETCDF

    lengths = np.asarray(dc_edge_m, dtype=np.float64)
    best: dict[str, Any] | None = None
    with NETCDF, Dataset(str(init)) as dataset:
        if "u" not in dataset.variables:
            return None
        wind = dataset.variables["u"]
        if wind.ndim not in (2, 3) or wind.shape[-2] != lengths.size:
            return None
        for first in range(0, lengths.size, EDGE_BLOCK):
            last = min(first + EDGE_BLOCK, lengths.size)
            block = wind[0, first:last, :] if wind.ndim == 3 else wind[first:last, :]
            speed = np.abs(np.ma.filled(np.ma.asarray(block, dtype=np.float64), np.nan))
            # A limited area's boundary edges may hold fill values: only winds the air can have are read.
            speed[~(speed < 400.0)] = 0.0
            courant = speed * float(dt_seconds) / lengths[first:last, None]
            where = int(np.argmax(courant))
            edge, level = divmod(where, courant.shape[1])
            value = float(courant[edge, level])
            if best is None or value > best["courant"]:
                best = {"courant": value, "wind_m_s": float(speed[edge, level]), "level": int(level) + 1,
                        "dc_edge_m": float(lengths[first + edge]), "edge": int(first + edge)}
    return best


def nominal_spacing(source: Any) -> float | None:
    """The mesh file's ``nominalMinDc`` in metres, or None: what the divergence damping's length is when
    config_len_disp is 0.  A file on the unit sphere (MPAS's own grid files) is scaled as its ``dcEdge`` is."""
    from netCDF4 import Dataset
    from .fullstep_lts_admission import EARTH_RADIUS_M
    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(str(source)) as dataset:
        if "nominalMinDc" not in dataset.variables:
            return None
        nominal = float(np.asarray(dataset.variables["nominalMinDc"][:]).reshape(-1)[0])
    return nominal if nominal >= 10.0 else nominal * EARTH_RADIUS_M


def refusal(*, dt_seconds: float, dc_edge_m: np.ndarray, source: str, init: Any, named_step: str | None,
            order: int, substeps: int, splits: int, split_transport: bool, coef_3rd_order: float,
            radiation_seconds: float | None, max_wind_m_s: float | None = None, smdiv: float = 0.1,
            len_disp_m: float = 0.0, nominal_m: float | None = None) -> str | None:
    """Why this step cannot run on this mesh, or None.

    ``named_step`` is how the user named it ("--dt", "the namelist's config_dt"), None for a default step."""
    from .timestep_admission import (CourantPolicy, SplitExplicitSchedule, TimestepAdmissionError, admit_timestep,
                                     edge_length_authority)

    policy = (CourantPolicy() if max_wind_m_s is None else
              CourantPolicy(max_characteristic_speed_m_s=float(max_wind_m_s),
                            max_characteristic_speed_source="--max-wind"))
    schedule = SplitExplicitSchedule(time_integration_order=int(order), acoustic_substeps=int(substeps),
                                     dynamics_splits=int(splits), split_dynamics_transport=bool(split_transport),
                                     coef_3rd_order=float(coef_3rd_order), smdiv=float(smdiv),
                                     len_disp_m=float(len_disp_m))
    try:
        admitted = admit_timestep(float(dt_seconds), edge_length_authority(np.asarray(dc_edge_m, dtype=np.float64),
                                                                           source=source, nominal_m=nominal_m),
                                  policy=policy, schedule=schedule, cadence_seconds=radiation_seconds)
    except TimestepAdmissionError as error:
        return str(error)
    if admitted.estimated_outer_courant <= admitted.admitted_courant or named_step is None:
        return None
    limit = admitted.admitted_courant
    largest = admitted.recommended_dt_seconds
    if max_wind_m_s is not None:
        return (f"{named_step} {float(dt_seconds):g} s is too long for the {float(max_wind_m_s):g} m/s of --max-wind on "
                f"this mesh: its shortest edge is {admitted.authority.minimum_m:.0f} m, so the step holds for winds up "
                f"to {limit * admitted.authority.minimum_m / float(dt_seconds):.0f} m/s.  Name --dt {largest:g} or "
                "smaller, or leave --dt out for the mesh's own step")
    held = start_courant(init, float(dt_seconds), dc_edge_m)
    if held is None or held["courant"] <= limit:
        return None
    return (f"{named_step} {float(dt_seconds):g} s is too long for this start: it already holds a wind of "
            f"{held['wind_m_s']:.0f} m/s on level {held['level']}, where the mesh's edge is {held['dc_edge_m']:.0f} m, "
            f"and that air would cross {held['courant']:.2f} edges a step (the scheme holds up to {limit:.2f}).  Name "
            f"--dt {largest:g} or smaller, or leave --dt out for the mesh's own step; --max-wind M_PER_S states a wind "
            "bound of your own and runs any step under it")


def registry_defaults(config: Any, names: Mapping[str, Any]) -> dict[str, Any]:
    """The route's own Registry defaults for ``names`` (``{option: type}``)."""
    import xml.etree.ElementTree as ET
    from .mpasphys.pool_v842 import registry_text
    from .mpasphys.route_table import framework_entry

    root = Path(os.fspath(framework_entry(config, "registry_source")()))
    found: dict[str, Any] = {}
    for option in ET.fromstring(registry_text(root / "src/core_atmosphere/Registry.xml")).findall(".//nml_option"):
        name = option.get("name")
        if name in names:
            text = str(option.get("default_value")).strip().strip(".").lower()
            found[name] = (text in ("true", "t") if names[name] is bool else names[name](text))
    return found
