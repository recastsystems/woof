"""GFS v17's gravity-wave drag on the ArWen physics route (EXPERIMENTAL, opt-in, off by default).

WHAT IT IS.  ``gwd_opt = 2`` as GFS v17 runs it: CCPP ``ugwpv1_gsldrag`` (the NOAA-GSL drag suite in its PSL form,
large-scale gravity-wave drag + blocking + turbulent form drag, small-scale off; and UGWP v1 non-stationary drag with
its heating and eddy mixing), the engine's GPU port :mod:`woof.core.ugwpv1_gsldrag` (ccpp-physics 8b1a00854f,
Apache-2.0).  This module hands it the WOOF-ArWen route's phase-one columns and adds its u, v and heating rates to the
phase-one tendencies, after the PBL, which is where GFS's physics driver calls it (suite_FV3_GFS_v17_p8_ugwpv1_tempo:
satmedmfvdifq, GFS_PBL_generic_post, GFS_GWD_generic_pre, ugwpv1_gsldrag).

THE SWITCH.  ``--physics gfs_v17_drag=true``, with the engine's own orographic drag off
(``--physics config_gwdo_scheme=off``): the GFS drag carries its own GSL orographic drag, so running both would
apply it twice, and a run asking for both is refused by name.  ``gfs_v17_drag_precision`` is ``single`` (the fast
path, default) or ``double`` (GFS's 64-bit physics, operation for operation).  Off (absent or false) nothing here is
built and the forecast is byte-identical to a run without this module.

INPUTS, GFS's convention.  Winds, temperature, the hydrostatic (moist) pressures at layers and interfaces and the
heights come from the phase-one preparation; specific humidity is qv/(1+qv); exner is (p/1e5)**(rd/cp) with GFS's
constants; geopotential is con_g times the height above the cell's surface (GFS: phii(:,1) = 0).  The PBL top level
(kpbl, one-based) and height, the surface layer's bulk Richardson number, the land/sea mask (with sea ice where
xice >= 0.5, MPAS's threshold) and the vegetation type come from the engine driver after this step's PBL.  The rain
is the seam's surface accumulation over the previous step, in metres (GFS hands the previous physics step's
precipitation).  The orographic statistics are the mesh's own: the GSL large- and small-scale sets
(woof.hex.ugwp_oro) and the cell's own highest terrain (the same module, m MSL) taken above the mean
terrain, as GFS's elvmax is.  The launch flux and the PSL length factor follow GFS's resolution ladder from the
mesh's mean spacing (60 km -> C192: 1.5 mPa, 6).
"""

from __future__ import annotations

import atexit
import json
import math
from dataclasses import dataclass, field
from datetime import timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .errors import ConfigurationRefusal

SCHEME_KEY = "gfs_v17_drag"
PRECISION_KEY = "gfs_v17_drag_precision"
KEYS = (SCHEME_KEY, PRECISION_KEY)
RECEIPT_SCHEMA = "gpuwm-hex.arwen-gfs-v17-drag/v1"
PRECISIONS = ("single", "double")


def _truth(key: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().strip(".").casefold()
    if text in ("true", "t", "1", "yes", "on"):
        return True
    if text in ("false", "f", "0", "no", "off"):
        return False
    raise ConfigurationRefusal(key, value, "a logical switch", f"{key}=true or false")


def typed_value(key: str, value: Any) -> Any:
    if key == SCHEME_KEY:
        return _truth(key, value)
    if key == PRECISION_KEY:
        text = str(value).strip().casefold()
        if text not in PRECISIONS:
            raise ConfigurationRefusal(key, value, "the drag runs in binary32 (fast) or binary64 (strict)",
                                       f"{key}=single or double")
        return text
    raise KeyError(key)


@dataclass(frozen=True)
class GfsDragRequest:
    enabled: bool
    precision: str = "single"

    def receipt(self) -> dict[str, Any]:
        return {"enabled": self.enabled, SCHEME_KEY: self.enabled, PRECISION_KEY: self.precision,
                "experimental": True}


def request_from(overrides: Mapping[str, Any] | None) -> GfsDragRequest:
    overrides = dict(overrides or {})
    enabled = typed_value(SCHEME_KEY, overrides[SCHEME_KEY]) if SCHEME_KEY in overrides else False
    precision = typed_value(PRECISION_KEY, overrides[PRECISION_KEY]) if PRECISION_KEY in overrides else "single"
    if PRECISION_KEY in overrides and not enabled:
        raise ConfigurationRefusal(PRECISION_KEY, overrides[PRECISION_KEY],
                                   f"it sets the GFS v17 drag's precision and {SCHEME_KEY} is off, so it would be "
                                   "recorded and never read", f"{SCHEME_KEY}=true with it, or leave it out")
    if enabled:
        gwdo = str(overrides.get("config_gwdo_scheme", "")).strip().casefold()
        if gwdo not in ("off", "none", "0"):
            raise ConfigurationRefusal(
                SCHEME_KEY, True,
                "the GFS v17 drag carries its own GSL orographic drag; with the engine's orographic drag also on "
                "the mountains would be felt twice", "config_gwdo_scheme=off with it")
        if _truth("config_ngw_scheme", overrides.get("config_ngw_scheme", False)):
            raise ConfigurationRefusal(
                SCHEME_KEY, True,
                "the GFS v17 drag carries UGWP v1's non-stationary drag; config_ngw_scheme would add it twice",
                "config_ngw_scheme=false (or leave it out) with it")
    return GfsDragRequest(enabled=enabled, precision=precision)


def host_request(host: Mapping[str, Any]) -> GfsDragRequest:
    resolution = host.get("physics_resolution") or {}
    return request_from(resolution.get("overrides"))


def _gsl_statistics_path(grid: Path) -> Path:
    """The mesh's GSL statistics file: the one beside the grid that records this mesh
    (``woof.hex.ugwp_oro.statistics_for``), else built at ``<mesh>.ugwp_oro_data.nc`` now."""
    from . import ugwp_oro

    grid = Path(grid)
    stem = grid.name.split(".grid.nc")[0]
    found = ugwp_oro.statistics_for(grid, (stem, f"hex-{stem}-native"))
    if found is not None:
        return found
    target = ugwp_oro.default_path(grid, stem)
    ugwp_oro.ensure(grid, target)
    return target


def _mesh_statistics(grid: Path) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, str]]:
    """(GSL ls/ss statistics, elvmax m MSL, provenance) for the mesh, built on first use and cached by hex."""
    from woof.netcdf_bridge import open_dataset
    from . import ugwp_oro

    names = tuple(f"{p}{s}" for s in ("ls", "ss") for p in
                  ("var2d", "con", "oa1", "oa2", "oa3", "oa4", "ol1", "ol2", "ol3", "ol4"))
    oro_path = _gsl_statistics_path(grid)
    ds = open_dataset(oro_path)
    oro = {k: np.asarray(ds.variables[k][:], dtype=np.float64).reshape(-1) for k in names}
    top_path = ugwp_oro.cell_maximum_for(grid, oro_path)
    top = open_dataset(top_path)
    elvmax = np.asarray(top.variables[ugwp_oro.CELL_MAXIMUM][:], dtype=np.float64).reshape(-1)
    return oro, elvmax, {"gsl_statistics": str(oro_path), "elvmax": str(top_path)}


@dataclass
class ArwenGfsDrag:
    """One backend's GFS v17 drag: the request, the engine object, the rain boundaries and the call count."""

    request: GfsDragRequest
    mesh_file: Path
    cell_area_m2: np.ndarray
    calls: int = 0
    _drag: Any = field(default=None, repr=False)
    _statics: Any = field(default=None, repr=False)
    _geometry: Any = field(default=None, repr=False)
    _boundary: tuple[float, Any] | None = field(default=None, repr=False)
    _previous: tuple[float, Any] | None = field(default=None, repr=False)
    _rain_seconds: float | None = None
    provenance: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    gpu_seconds: float = 0.0
    timed_calls: int = 0
    first_call_seconds: float | None = None
    columns_count: int | None = None
    _pending: list = field(default_factory=list, repr=False)

    @staticmethod
    def _cumulative_rain(seam: Any) -> Any:
        buckets = seam.accumulated_precipitation()
        total = None
        for name in ("RAINC", "RAINNC"):
            value = buckets.get(name)
            if value is not None:
                total = value if total is None else total + value
        return total

    def before_phase1(self, seam: Any, start_seconds: float) -> None:
        """Sample the seam's accumulated rain at this step's boundary (the previous step's rain is the
        difference of the last two boundaries).  A repeated boundary keeps the pair it has."""
        start_seconds = float(start_seconds)
        if self._boundary is not None and self._boundary[0] == start_seconds:
            return
        total = self._cumulative_rain(seam)
        self._previous = self._boundary if (self._boundary is not None and self._boundary[0] < start_seconds) else None
        self._boundary = (start_seconds, None if total is None else total.copy())

    def _step_rain_m(self, ncol: int, cp: Any, dtype) -> Any:
        if self._previous is None or self._boundary is None or self._previous[1] is None or self._boundary[1] is None:
            self._rain_seconds = None
            return cp.zeros(ncol, dtype=dtype)
        self._rain_seconds = self._boundary[0] - self._previous[0]
        rain = cp.maximum(self._boundary[1] - self._previous[1], 0.0)
        return cp.ascontiguousarray(rain.reshape(ncol), dtype=dtype) * dtype(1.0e-3)

    def _build(self, prepared: Any, vertical: Any, lat_cell: Any, nlev: int, ncol: int, cp: Any) -> None:
        from woof.core import ugwpv1_gsldrag as port

        rdzw = np.asarray(cp.asnumpy(cp.asarray(vertical.rdzw)), dtype=np.float64)[:nlev]
        dzu = np.asarray(cp.asnumpy(cp.asarray(vertical.dzu)), dtype=np.float64)[:nlev]
        zu = np.zeros(nlev)
        zu[0] = 0.5 / rdzw[0]
        for k in range(1, nlev):
            zu[k] = zu[k - 1] + dzu[k]
        area = np.asarray(self.cell_area_m2, dtype=np.float64).reshape(-1)[:ncol]
        settings = port.GfsV17DragSettings.for_mesh(float(np.sqrt(np.mean(area))))
        self.settings = settings.receipt()
        # On a variable mesh (largest cell spacing at least twice the smallest) each cell takes the GFS resolution
        # row of its own size, as the gfs_v17 suite's drag does (woof.core.ugwpv1_gsldrag.column_rows); a
        # quasi-uniform mesh keeps the one row of its mean spacing, byte for byte.  Engines without the per-cell
        # rows keep the one row.
        column_rows = getattr(port, "column_rows", None)
        rows = column_rows(area, area, None) if column_rows is not None else None
        if rows is not None:
            self.settings["column_rows"] = rows.receipt()
        dt = np.float64 if self.request.precision == "double" else np.float32
        self._drag = port.GfsV17Drag(zu, settings, precision=self.request.precision, threads=min(ncol, 65536),
                                     **({"rows": rows} if rows is not None else {}))
        oro, elvmax_msl, self.provenance = _mesh_statistics(self.mesh_file)
        terrain = cp.asnumpy(cp.asarray(prepared.z_p)[0, :ncol]).astype(np.float64)
        statics = port.mesh_statics({k: v[:ncol] for k, v in oro.items()}, elvmax_msl[:ncol], terrain, dtype=dt)
        self._statics = {k: cp.asarray(v) for k, v in statics.items()}
        lat = np.asarray(cp.asnumpy(cp.asarray(lat_cell)), dtype=np.float64)[:ncol]
        self._geometry = {"dx": cp.asarray(np.sqrt(area).astype(dt)),
                          "xlat_d": cp.asarray(np.degrees(lat).astype(dt)),
                          "sinlat": cp.asarray(np.array([math.sin(x) for x in lat]).astype(dt))}

    def apply(self, prepared: Any, *, du: Any, dv: Any, dtheta: Any, dt: float, start_seconds: float,
              vertical: Any, lat_cell: Any, seam: Any):
        """``(du, dv, dtheta)`` with GFS v17's drag added (new arrays; the inputs are not written)."""
        import time
        import cupy as cp
        from woof.core import ugwpv1_gsldrag as port

        started = time.perf_counter()
        self._harvest(cp, wait=False)
        nlev, ncol = (int(n) for n in du.shape)
        self.columns_count = ncol
        if self._drag is None:
            self._build(prepared, vertical, lat_cell, nlev, ncol, cp)
        rd = self._drag.dtype
        begin, end = cp.cuda.Event(), cp.cuda.Event()
        begin.record()
        pc = port.GFS_PHYSCONS

        def mass(a):
            return cp.ascontiguousarray(cp.asarray(a)[:nlev, :ncol], dtype=rd)

        def iface(a):
            return cp.ascontiguousarray(cp.asarray(a)[:nlev + 1, :ncol], dtype=rd)

        qv = mass(prepared.species_p["qv"])
        prsl = mass(prepared.pres_hyd_p)
        zi = iface(prepared.z_p)
        zs = zi[0:1]
        g = rd(pc["g"])
        f = seam._driver.fields

        def surface(name, dtype):
            return cp.ascontiguousarray(cp.asarray(f[name]).reshape(-1)[:ncol], dtype=dtype)

        xland = surface("xland", rd)
        xice = surface("xice", rd)
        slmsk = cp.where(xland < rd(1.5), rd(1.0), cp.where(xice >= rd(0.5), rd(2.0), rd(0.0)))
        cols = {
            "u": mass(prepared.u_p), "v": mass(prepared.v_p), "t": mass(prepared.t_p), "q": qv / (rd(1.0) + qv),
            "prsl": prsl, "prslk": (prsl / rd(1.0e5)) ** rd(pc["rd"] / pc["cp"]),
            "phil": (mass(prepared.zmid_p) - zs) * g, "prsi": iface(prepared.pres2_hyd_p), "phii": (zi - zs) * g,
            "kpbl": surface("kpbl", cp.int32), "hpbl": surface("pblh", rd), "br1": surface("br", rd),
            "slmsk": slmsk, "vtype": surface("ivgtyp", cp.int32), "rain": self._step_rain_m(ncol, cp, rd),
            **self._geometry,
        }
        out = self._drag.run(cols, self._statics, dtp=float(dt))
        exner = cp.asarray(prepared.pi_p)[:nlev, :ncol]
        du = du + out["du_gw"].astype(du.dtype)
        dv = dv + out["dv_gw"].astype(dv.dtype)
        dtheta = dtheta + (out["dt_gw"] / exner).astype(dtheta.dtype)
        self._accumulate(out, prsl, cp, float(start_seconds) + float(dt))
        end.record()
        if self.calls == 0:
            end.synchronize()
            self.first_call_seconds = time.perf_counter() - started
        else:
            self._pending.append((begin, end))
        self.calls += 1
        return du, dv, dtheta

    def _accumulate(self, out: Mapping[str, Any], prsl: Any, cp: Any, end_seconds: float) -> None:
        """Diagnostics for the proof, only when WOOF_HEX_GFS_DRAG_MEANS names a folder: the drag's time-mean
        tendencies (orographic and non-stationary u and v, heating), surface stress, launch flux and layer
        pressure, written as one npz per window (WOOF_HEX_GFS_DRAG_MEANS_SECONDS, default 86400 s)."""
        import os
        folder = os.environ.get("WOOF_HEX_GFS_DRAG_MEANS")
        if not folder:
            return
        window = float(os.environ.get("WOOF_HEX_GFS_DRAG_MEANS_SECONDS", "86400"))
        names = ("du_oro", "dv_oro", "du_ngw", "dv_ngw", "dt_ngw", "dusfc", "dvsfc", "tau_ngw")
        acc = getattr(self, "_acc", None)
        if acc is None:
            acc = self._acc = {"n": 0, **{k: cp.zeros(out[k].shape, dtype=cp.float64) for k in names},
                               "prsl": cp.zeros(prsl.shape, dtype=cp.float64)}
        for k in names:
            acc[k] += out[k]
        acc["prsl"] += prsl
        acc["n"] += 1
        if end_seconds + 1e-6 >= window * (int(getattr(self, "_windows", 0)) + 1):
            n = acc["n"]
            path = Path(folder) / f"gfs_drag_means_{int(round(end_seconds)):08d}s.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, calls=n, end_seconds=end_seconds,
                     xlat_d=cp.asnumpy(self._geometry["xlat_d"]).astype(np.float32),
                     **{k: (cp.asnumpy(acc[k]) / n).astype(np.float32) for k in names + ("prsl",)})
            self._windows = int(getattr(self, "_windows", 0)) + 1
            self._acc = None

    def _harvest(self, cp: Any, *, wait: bool) -> None:
        while self._pending and (wait or self._pending[0][1].done):
            begin, end = self._pending.pop(0)
            end.synchronize()
            self.gpu_seconds += cp.cuda.get_elapsed_time(begin, end) / 1000.0
            self.timed_calls += 1

    def final_receipt(self) -> dict[str, Any]:
        if self._pending:
            import cupy as cp
            self._harvest(cp, wait=True)
        receipt = self.receipt()
        receipt["gpu_seconds_per_call"] = (self.gpu_seconds / self.timed_calls) if self.timed_calls else None
        return receipt

    def receipt(self) -> dict[str, Any]:
        return {
            "schema": RECEIPT_SCHEMA, **self.request.receipt(),
            "scheme": "GFS v17 ugwpv1_gsldrag (drag_suite_psl + UGWP v1 NGW), woof.core.ugwpv1_gsldrag",
            "where": "WOOF-ArWen phase one, after the PBL, added to du/dv/dtheta (engine orographic drag off)",
            "settings": self.settings, "statistics": self.provenance, "calls": self.calls,
            "columns": self.columns_count, "rain_window_seconds": self._rain_seconds,
            "first_call_seconds": self.first_call_seconds, "gpu_seconds_after_first_call": self.gpu_seconds,
            "timed_calls": self.timed_calls,
        }


def attach(backend: Any, host: Mapping[str, Any], *, mesh_file: Path, cell_area_m2: np.ndarray) -> dict | None:
    """Give ``backend`` the drag when the run asks for it; ``None`` (nothing bound) otherwise."""
    request = host_request(host)
    if not request.enabled:
        return None
    from .cuda_arwen_physics_v841 import PersistentTwoPhaseCudaPhysicsBackendV841

    if not isinstance(backend, PersistentTwoPhaseCudaPhysicsBackendV841):
        raise ConfigurationRefusal(SCHEME_KEY, True, "this backend has no WOOF-ArWen phase one to add the drag to",
                                   "a WOOF-ArWen-route suite (tempo_edmf)")
    drag = ArwenGfsDrag(request=request, mesh_file=Path(mesh_file), cell_area_m2=np.asarray(cell_area_m2))
    backend._gfs_v17_drag = drag

    def report() -> None:
        try:
            print(json.dumps({"gfs_v17_drag_final": drag.final_receipt()}), flush=True)
        except Exception as error:  # noqa: BLE001 - a report must never replace the run's outcome
            print(f"gfs_v17_drag_final not read: {type(error).__name__}: {error}", flush=True)

    atexit.register(report)
    return drag.receipt()
