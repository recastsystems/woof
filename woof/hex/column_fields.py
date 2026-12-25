"""Sea-level pressure, 500 hPa height, CAPE and CIN in every history frame of the ArWen-physics and ``gfs_v17`` routes.

A run on an MPAS suite writes them in its ``diag`` file. The default global run's files had none of them (0.7.13): they
came as maps or in the run's own store only, and a script had to form them from the model levels. They are written under
MPAS's names and in its units (``mslp`` Pa, ``height_500hPa`` m, ``cape`` and ``cin`` J kg^{-1}) by the same kernels the
MPAS suites use (mpasdiag.isobaric, mpasdiag.convective_v842), read from the state at the frame's own time.

The columns are taken a block at a time, so what a frame needs on the card does not grow with the mesh: about
``BLOCK_CELLS * (30 * levels) * 4`` bytes. Nothing in the forecast is written to: the forecast is the same words with the
fields and without them. ``WOOF_HEX_COLUMN_FIELDS=off`` leaves them out.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ENV = "WOOF_HEX_COLUMN_FIELDS"
#: {history name: (units, long name)}, MPAS's own (mpas_isobaric_diagnostics, mpas_convective_diagnostics Registry).
FIELDS: dict[str, tuple[str, str]] = {
    "mslp": ("Pa", "Mean sea-level pressure"),
    "height_500hPa": ("m", "Geometric height interpolated to 500 hPa"),
    "cape": ("J kg^{-1}", "Convective available potential energy"),
    "cin": ("J kg^{-1}", "Convective inhibition"),
}
BLOCK_CELLS = 16384
#: What a partition hands over for a field it could not form: netCDF's own fill word, which readers show as missing.
MISSING = np.float32(9.969209968386869e36)

_said: set[str] = set()


def enabled() -> bool:
    return (os.environ.get(ENV) or "on").strip().lower() not in ("off", "0", "false", "no")


def _fail(error: BaseException) -> None:
    """Said once: a diagnostic never stops a forecast."""
    text = f"{type(error).__name__}: {error}"
    if text not in _said:
        _said.add(text)
        print(f"column_fields: {', '.join(FIELDS)} not written: {text}", file=sys.stderr, flush=True)


def block(cp: Any, *, theta_m: Any, exner: Any, pressure: Any, qv: Any, zgrid: Any) -> Any:
    """The four fields, in ``FIELDS`` order, of one block of columns: float32 (level, cell) arrays from the ground up,
    ``pressure`` in Pa and ``zgrid`` with one more level."""
    from .mpasdiag import isobaric
    from .mpasdiag.convective_v842 import FIELDS as CONVECTIVE, ConvectiveDiagnostics

    nl, n = pressure.shape
    # A region's or a partition's arrays can end in a column that is no part of the forecast. It stands in as a copy of a
    # real one, since the pressure search below runs over all columns together, and comes out as the missing word.
    whole = ((pressure > 0).all(axis=0) & (theta_m > 0).all(axis=0) & (exner > 0).all(axis=0)
             & (zgrid[1:] > zgrid[:-1]).all(axis=0))
    pick = cp.where(whole, cp.arange(n), cp.argmax(whole))
    theta_m, exner, pressure, qv, zgrid = (cp.ascontiguousarray(a[:, pick]) for a in (theta_m, exner, pressure, qv, zgrid))
    hectopascals = pressure * cp.float32(0.01)
    out = cp.empty((len(FIELDS), n), dtype=cp.float32)
    rows = {name: cp.ascontiguousarray(value.T) for name, value in
            (("theta_m", theta_m), ("exner", exner), ("qv", qv), ("p", hectopascals), ("z", zgrid))}
    ratio = cp.float32(np.float32(461.6) / np.float32(287.0))
    temperature = rows["theta_m"] / (cp.float32(1.0) + ratio * rows["qv"]) * rows["exner"]
    # The columns themselves (mpas_isobaric_diagnostics.F:1094-1227); compute_slp's rule that one column with no level
    # 100 hPa above its ground empties the whole field is left out, and that column alone is missing.
    sea = cp.zeros(n, dtype=cp.float32)
    isobaric._launch("slp_columns", n, (n, nl, rows["p"], cp.ascontiguousarray(temperature), rows["z"], rows["qv"], sea,
                                        cp.zeros(1, dtype=cp.int32)))
    out[0] = cp.where(sea > 0, sea * cp.float32(100.0), MISSING)
    interfaces = cp.empty((nl + 1, n), dtype=cp.float32)
    # The kernel reads pressure with one column of padding (native nCells+1) and the heights with the row length given.
    padded = cp.ascontiguousarray(cp.concatenate((hectopascals, hectopascals[:, :1]), axis=1))
    isobaric._launch("prepare_interfaces", n * (nl + 1), (n, nl, n, padded, zgrid, interfaces))
    downward = lambda values: cp.ascontiguousarray(values[::-1].T)   # noqa: E731  (cell, level), pressure increasing
    level = cp.full((n, 1), 500.0, dtype=cp.float32)
    out[1] = isobaric.interp_tofixed_pressure(downward(interfaces), downward(zgrid), level)[:, 0]
    words = cp.zeros((len(CONVECTIVE), n), dtype=cp.float32)
    calm = cp.zeros((n, nl), dtype=cp.float32)      # the winds: read for shear and helicity only, not asked for here
    ConvectiveDiagnostics(words, n, nl, ()).compute(
        {"zgrid": rows["z"], "uReconstructZonal": calm, "uReconstructMeridional": calm, "theta_m": rows["theta_m"],
         "qv": rows["qv"], "exner": rows["exner"], "pressure_base": cp.ascontiguousarray(pressure.T),
         "pressure_p": calm}, ("cape", "cin"))
    out[2], out[3] = words[CONVECTIVE.index("cape")], words[CONVECTIVE.index("cin")]
    return cp.where(whole, out, MISSING)


def fields(driver: Any, scalar_names: Sequence[str], *, cp: Any = None, form=block) -> dict[str, np.ndarray]:
    """{name: one value a cell} of the driver's committed atmosphere, on the host; {} when off or not formed."""
    if not enabled():
        return {}
    try:
        if cp is None:
            import cupy as cp
        atmosphere = driver.atmosphere
        saved, base = atmosphere.saved, atmosphere.reference.pressure_base
        moisture = atmosphere.state.scalars[list(scalar_names).index("qv")]
        cells = int(saved.theta_m.shape[-1])
        out = cp.empty((len(FIELDS), cells), dtype=cp.float32)
        for begin in range(0, cells, BLOCK_CELLS):
            take = slice(begin, min(cells, begin + BLOCK_CELLS))
            part = lambda array: array[:, take].astype(cp.float32)   # noqa: E731
            out[:, take] = form(cp, theta_m=part(saved.theta_m), exner=part(saved.exner), qv=part(moisture),
                                pressure=(base[:, take] + saved.pressure_perturbation[:, take]).astype(cp.float32),
                                zgrid=part(atmosphere.vertical.zgrid))
        host = cp.asnumpy(out) if hasattr(cp, "asnumpy") else np.asarray(out)
        return {name: np.ascontiguousarray(host[row]) for row, name in enumerate(FIELDS)}
    except Exception as error:  # noqa: BLE001
        _fail(error)
        return {}


def rank_fields(driver: Any, scalar_names: Sequence[str]) -> Mapping[str, np.ndarray]:
    """``fields`` for one partition of a run on several: every partition hands the same names, so one that could not
    form them hands the missing word."""
    found = fields(driver, scalar_names)
    if found or not enabled():
        return found
    cells = int(driver.atmosphere.saved.theta_m.shape[-1])
    return {name: np.full(cells, MISSING, dtype=np.float32) for name in FIELDS}
