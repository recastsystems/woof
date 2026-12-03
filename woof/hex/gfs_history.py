"""The GFS v17 history stream: the fields a GFS forecast file carries, as GFS writes them, from a hex forecast.

What it writes.  Beside every history frame ``cuda-history.<valid>.nc`` an armed run writes ``gfs-sfcf.<valid>.nc``:
one variable per atmosphere line of the public GFS diag table (``data/gfs-v17-history.v1.json``, 186 lines: the 3-D
``fv3_history`` set and the 2-D ``fv3_history2d`` set), under GFS's output name, with GFS's units and GFS's time
operation:

* ``inst``: the value at the frame;
* ``ave``: the mean of every physics step's value since the bucket began (fhzero bucket, or the b bucket);
* ``rate`` / ``acc``: an accumulated amount since the bucket began, as an amount (kg m-2) or a mean rate
  (kg m-2 s-1), from the engine's own run-total accumulators, so it is exact to the step;
* ``max`` / ``min``: the extreme over every physics step of the bucket (2 m temperature and humidity) or of the
  hour (10 m wind, ``maximum_hourly_diagnostics``);
* ``derived``: formed at the frame from the frame's own state (temperature from theta and pressure, specific
  humidity from the mixing ratio, layer thicknesses from the height grid, column water, soil layers).

Buckets reset after the frame at a multiple of their length (``fhzero``; ``fhzero_b`` 0 never resets: the run total),
as GFS resets its diagnostics after writing.  The settings are the table's (our fhzero 1: hourly buckets; fhzero_array
1, 0); ``WOOF_HEX_GFS_FHZERO`` / ``WOOF_HEX_GFS_FHZERO_B`` set others (operational GFS uses 6).

A line whose quantity no scheme of the run produces is not invented: the file carries no variable for it, and the
file's ``gfs_absent`` attribute and the receipt name every such line with the physics component that produces it.  The
gfs_v17 schemes publish their diagnostics under the names in each row's ``sources`` (first found wins), so the same
writer fills more lines as each scheme lands, with no change here.

Cost.  Armed only by ``WOOF_HEX_GFS_HISTORY=1`` (default off: a run without it constructs nothing, compiles
nothing and writes the same files byte for byte).  Armed: a handful of elementwise device folds per physics step
(no host sync), one device-to-host copy of the surface rows per frame, one extra netCDF file per frame written on
the capture thread.

The file is MPAS-shaped (``Time``, ``nCells``, ``nVertLevels``, ``xtime``, ``latCell``/``lonCell``), so the
products path reads it as a history: ``rw_mpas_convert --field-set record`` carries every plane under its own name
and the renderer draws it as ``var:<name>``.
"""

from __future__ import annotations

import collections
import contextlib
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Mapping

import numpy as np

ENV = "WOOF_HEX_GFS_HISTORY"
TABLE_PATH = Path(__file__).with_name("data") / "gfs-v17-history.v1.json"
SCHEMA = "gpuwm-hex.gfs-history-receipt/v1"
#: the stream's running state in a forecast checkpoint (``checkpoint[CHECKPOINT_KEY]``)
CHECKPOINT_KEY = "gfs_history"
STATE_SCHEMA = "gpuwm-hex.gfs-history-state/v1"
GRAV = 9.80616          # MPAS gravity (mpas_constants)
RGAS, CP_AIR, P0 = 287.0, 1003.0, 1.0e5
SOIL_DZ = (0.1, 0.3, 0.6, 1.0)   # Noah / Noah-MP 4-layer thicknesses (m)

_WRITE_LOCK = threading.Lock()

#: Instantaneous rows the history frame carries itself: GFS name -> our history name.
FRAME_INST = {"tmp2m": "t2", "ugrd10m": "u10", "vgrd10m": "v10", "tmpsfc": "tsk", "hpbl": "pblh", "shtfl": "hfx",
              "lhtfl": "lh", "dswrf": "swdown", "dlwrf": "glw", "weasd": "snow", "snod": "snowh", "icec": "xice"}


def enabled(suite_enabled: bool | None = None) -> bool:
    """True when armed by WOOF_HEX_GFS_HISTORY (explicit override) or by the suite row's gfs_history key."""
    raw = os.environ.get(ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in ("1", "on", "true", "yes")
    return bool(suite_enabled)


def load_table(path: Path | None = None) -> dict[str, Any]:
    doc = json.loads(Path(path or TABLE_PATH).read_text())
    if doc.get("schema") != "gpuwm-hex.gfs-v17-history/v1":
        raise ValueError(f"{path or TABLE_PATH}: not a gfs-v17-history/v1 table")
    return doc


def settings_from_env(table: Mapping[str, Any]) -> dict[str, float]:
    s = dict(table["settings"])
    for key, env in (("fhzero_hours", "WOOF_HEX_GFS_FHZERO"), ("fhzero_b_hours", "WOOF_HEX_GFS_FHZERO_B")):
        if os.environ.get(env):
            s[key] = float(os.environ[env])
    return s


def _period(settings: Mapping[str, float], reset: str) -> float:
    """Seconds between resets; 0 = never."""
    if reset == "fhzero":
        return 3600.0 * float(settings["fhzero_hours"])
    if reset == "fhzero_b":
        return 3600.0 * float(settings["fhzero_b_hours"])
    if reset == "hourly":
        return float(settings["hourly_seconds"])
    return 0.0


def _due(t: float, period: float) -> bool:
    if period <= 0.0:
        return False
    k = round(t / period)
    return k > 0 and abs(t - k * period) < 1.0e-6 * max(1.0, period)


class GfsHistory:
    """On-device bucket accumulators for the 2-D rows; the frame-derived rows are formed at write time.

    ``xp`` is the array module of the step fields (CuPy on the card, NumPy in the unit tests)."""

    def __init__(self, xp: Any, *, n_cells: int, table: Mapping[str, Any] | None = None,
                 settings: Mapping[str, float] | None = None, t0_seconds: float = 0.0) -> None:
        self.xp = xp
        self.n = int(n_cells)
        self.table = dict(table or load_table())
        self.settings = dict(settings or settings_from_env(self.table))
        self.rows = [r for r in self.table["rows"] if not r["duplicate_of_earlier_line"]]
        self.error: str | None = None
        self.found: dict[str, str] = {}          # row name -> the source that filled it
        self.ave: dict[str, Any] = {}            # name -> running sum of value*dt
        self.ext: dict[str, Any] = {}            # name -> running extreme
        self.base: dict[str, Any] = {}           # (reset) -> {accumulator name -> bucket-start amount}
        self.start = {"fhzero": t0_seconds, "fhzero_b": t0_seconds, "hourly": t0_seconds, "none": t0_seconds}
        self.seconds = {"fhzero": 0.0, "fhzero_b": 0.0, "hourly": 0.0}
        self.last: dict[str, Any] = {}           # last step's fields (instantaneous rows)
        self.prev_total = None                   # run-total precipitation one step earlier (tprcp)
        self.wind_at_max: dict[str, Any] = {}
        self.steps = 0

    # ---------------------------------------------------------------------------------------------------------
    def _pick(self, row: Mapping[str, Any], fields: Mapping[str, Any]) -> tuple[str | None, Any]:
        for src in row["sources"]:
            if src.startswith("frame:") or src == "zgrid":
                continue
            if src in fields:
                return src, fields[src]
        return None, None

    def update(self, fields: Mapping[str, Any], *, t_seconds: float, dt_seconds: float) -> None:
        """Fold one physics step's committed fields (ending at ``t_seconds``)."""
        if self.error is not None:
            return
        xp = self.xp
        dt = float(dt_seconds)
        for key in self.seconds:
            self.seconds[key] += dt
        for row in self.rows:
            op = row["op"]
            if op not in ("ave", "max", "min"):
                continue
            src, value = self._pick(row, fields)
            if src is None:
                continue
            self.found[row["name"]] = src
            name = row["name"]
            if op == "ave":
                v = value.astype(xp.float64) * dt
                self.ave[name] = v if name not in self.ave else self.ave[name] + v
            elif name in ("wind10m_max", "u10m_max", "v10m_max"):
                if name != "wind10m_max":
                    continue
                speed = fields["wind10m"]
                if name not in self.ext:
                    self.ext[name] = speed.copy()
                    self.wind_at_max = {"u10m_max": fields["u10"].copy(), "v10m_max": fields["v10"].copy()}
                else:
                    larger = speed > self.ext[name]
                    self.ext[name] = xp.where(larger, speed, self.ext[name])
                    for comp, src_name in (("u10m_max", "u10"), ("v10m_max", "v10")):
                        self.wind_at_max[comp] = xp.where(larger, fields[src_name], self.wind_at_max[comp])
                self.found["u10m_max"] = self.found["v10m_max"] = "u10,v10 at the hourly maximum speed"
            else:
                pick = xp.maximum if op == "max" else xp.minimum
                self.ext[name] = value.copy() if name not in self.ext else pick(self.ext[name], value)
        if "precip_total" in fields:
            self.prev_total = self.last.get("precip_total")
        self.last = dict(fields)
        self.steps += 1

    def seed(self, fields: Mapping[str, Any], *, t_seconds: float) -> None:
        """The run's start state: bucket-start amounts of every accumulator, and the instantaneous fields."""
        self.last = dict(fields)
        for row in self.rows:
            if row["op"] in ("ave", "max", "min"):
                src, _ = self._pick(row, fields)
                if src is not None:
                    self.found[row["name"]] = src
        for key in self.start:
            self.start[key] = float(t_seconds)
        for reset in ("fhzero", "fhzero_b"):
            self.base[reset] = {k: fields[k].copy() for k in ("precip_total", "rainc", "rainnc", "snownc",
                                                              "graupelnc") if k in fields}

    # ---------------------------------------------------------------------------------------------------------
    def take(self, t_seconds: float) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """The surface rows at a frame ending at ``t_seconds`` (host float32 arrays), then the due resets."""
        names, block, short = self.take_device(t_seconds)
        return rows_from_block(names, _host(block, self.xp), short), {}

    def take_device(self, t_seconds: float) -> tuple[list[str], Any, dict[str, np.ndarray]]:
        """The surface rows at a frame ending at ``t_seconds`` as ONE (rows, n) float32 array on the card, then the
        due resets.  Every row is formed on the card in this one pass and cast to float32 there (the same IEEE
        round-to-nearest cast NumPy did on the host), so the frame needs one device-to-host copy, which the
        caller queues without a sync (:func:`rows_from_block` splits it on the host).  A row shorter than the
        mesh (never seen; the file names it absent by its size) is copied here, as before."""
        out = self._rows_device(t_seconds)
        xp = self.xp
        names = [k for k, v in out.items() if int(v.size) >= self.n]
        short = {k: np.ascontiguousarray(_host(v, xp), dtype=np.float32).reshape(-1)
                 for k, v in out.items() if int(v.size) < self.n}
        block = xp.empty((len(names), self.n), dtype=xp.float32)
        for index, name in enumerate(names):
            block[index] = out[name].reshape(-1)[: self.n]
        self._reset_after(t_seconds)
        return names, block, short

    def _rows_device(self, t_seconds: float) -> dict[str, Any]:
        xp = self.xp
        out: dict[str, Any] = {}
        status: dict[str, str] = {}
        f = self.last
        for row in self.rows:
            name, op, reset = row["name"], row["op"], row["reset"]
            if op == "inst":
                if row["sources"] and row["sources"][0].startswith("frame:"):
                    continue
                src, value = self._pick(row, f)
                if src is not None:
                    out[name] = value
                    self.found[name] = src
            elif op == "ave":
                if name in self.ave:
                    secs = self.seconds[reset]
                    out[name] = self.ave[name] / secs if secs > 0 else self.ave[name] * 0.0
                elif name in self.found and self.steps == 0:
                    out[name] = xp.zeros(self.n, dtype=xp.float32)     # f000: nothing folded yet, as GFS writes
            elif op in ("max", "min"):
                if name in self.ext:
                    out[name] = self.ext[name]
                elif name in self.wind_at_max:
                    out[name] = self.wind_at_max[name]
            elif op in ("rate", "acc"):
                src = next((s for s in row["sources"] if s in f), None)
                if src is not None and src in self.base.get(reset, {}):
                    amount = f[src].astype(xp.float64) - self.base[reset][src].astype(xp.float64)
                    if op == "acc":
                        out[name] = amount
                    else:
                        secs = t_seconds - self.start[reset]
                        out[name] = amount / secs if secs > 0 else amount * 0.0
                    self.found[name] = src
        # rows formed from step fields
        if "uswrf_ave" in self.ave and "dswrf_ave" in self.ave:
            up, dn = self.ave["uswrf_ave"], self.ave["dswrf_ave"]
            out["albdo_ave"] = xp.where(dn > 0, 100.0 * up / xp.where(dn > 0, dn, 1.0), 0.0)
            self.found["albdo_ave"] = "uswrf_ave / dswrf_ave"
        if "q2" in f:
            out["spfh2m"] = f["q2"] / (1.0 + f["q2"])
            self.found["spfh2m"] = "q2 / (1 + q2)"
            for name in ("spfhmax_max2m", "spfhmin_min2m"):
                if name in out:
                    out[name] = out[name] / (1.0 + out[name])
        if "precip_total" in f and self.prev_total is not None:
            out["tprcp"] = (f["precip_total"] - self.prev_total) * 1.0e-3
            self.found["tprcp"] = "run-total precipitation, last step's increment, mm -> m"
        if "xland" in f:
            land = xp.where(f["xland"] < 1.5, 1.0, 0.0)
            if "xice" in f:
                land = xp.where(f["xice"] >= 0.15, 2.0, land)
            out["land"] = land
            self.found["land"] = "xland, xice (min_seaice 0.15)"
        return out

    def _reset_after(self, t_seconds: float) -> None:
        f = self.last
        # resets after the frame, as GFS zeroes its buckets after writing
        for reset in ("fhzero", "fhzero_b", "hourly"):
            if _due(t_seconds, _period(self.settings, reset)):
                self.start[reset] = t_seconds
                self.seconds[reset] = 0.0
                for row in self.rows:
                    if row["reset"] == reset:
                        self.ave.pop(row["name"], None)
                        self.ext.pop(row["name"], None)
                        if row["name"] in ("u10m_max", "v10m_max"):
                            self.wind_at_max.pop(row["name"], None)
                if reset in self.base:
                    self.base[reset] = {k: f[k].copy() for k in self.base[reset] if k in f}

    # ---------------------------------------------------------------------------------------------------------
    def export_state(self) -> dict[str, Any]:
        """The running state a resumed run continues from (host arrays): the averages, extremes, bucket starts
        and clocks after this frame's resets.  The last step's fields are not carried: the resume's seed reads
        them from the restored model."""
        xp = self.xp

        def host(value: Any) -> Any:
            return None if value is None else np.array(_host(value, xp), order="C")

        return {"schema": STATE_SCHEMA, "n": self.n, "settings": dict(self.settings), "found": dict(self.found),
                "ave": {k: host(v) for k, v in self.ave.items()}, "ext": {k: host(v) for k, v in self.ext.items()},
                "base": {r: {k: host(v) for k, v in d.items()} for r, d in self.base.items()},
                "start": dict(self.start), "seconds": dict(self.seconds), "prev_total": host(self.prev_total),
                "wind_at_max": {k: host(v) for k, v in self.wind_at_max.items()}, "steps": int(self.steps)}

    def restore_state(self, payload: Mapping[str, Any]) -> None:
        """Continue the checkpointed stream (after :meth:`seed` at the resume step)."""
        if not isinstance(payload, Mapping) or payload.get("schema") != STATE_SCHEMA:
            raise ValueError(f"not a GFS-format stream state ({STATE_SCHEMA})")
        if int(payload["n"]) != self.n:
            raise ValueError(f"the checkpoint's stream has {payload['n']} cells, this run {self.n}")
        if dict(payload["settings"]) != self.settings:
            raise ValueError(f"the checkpoint's buckets were kept with {dict(payload['settings'])}, this run asks "
                             f"for {self.settings} (WOOF_HEX_GFS_FHZERO / WOOF_HEX_GFS_FHZERO_B)")
        xp = self.xp

        def dev(value: Any) -> Any:
            return None if value is None else xp.asarray(value)

        self.found.update(payload["found"])
        self.ave = {k: dev(v) for k, v in payload["ave"].items()}
        self.ext = {k: dev(v) for k, v in payload["ext"].items()}
        self.base = {r: {k: dev(v) for k, v in d.items()} for r, d in payload["base"].items()}
        self.start = dict(payload["start"])
        self.seconds = dict(payload["seconds"])
        self.prev_total = dev(payload["prev_total"])
        self.wind_at_max = {k: dev(v) for k, v in payload["wind_at_max"].items()}
        self.steps = int(payload["steps"])

    def fail(self, where: str, error: BaseException) -> None:
        self.error = f"{where}: {type(error).__name__}: {error}"
        print(f"gfs_history: stopped ({self.error}); the forecast goes on without the GFS stream",
              file=sys.stderr, flush=True)


def _host(value: Any, xp: Any) -> np.ndarray:
    if xp is np:
        return np.asarray(value)
    return xp.asnumpy(value)


def rows_from_block(names: list[str], block: np.ndarray, short: Mapping[str, np.ndarray] | None = None
                    ) -> dict[str, np.ndarray]:
    """The host rows of :meth:`GfsHistory.take_device`'s block (views of it, float32, in the old order)."""
    rows = {name: block[index] for index, name in enumerate(names)}
    rows.update(short or {})
    return rows


# ------------------------------------------------------------------------------------------------------------
# step fields from the ArWen-physics route's engine driver

def step_fields(backend: Any, xp: Any) -> dict[str, Any]:
    """The committed fields of the step that just ended, by our names, as device views (no copies, no sync)."""
    seam = getattr(backend, "_seam", None)
    drv = getattr(seam, "_driver", None)
    if drv is None:
        raise RuntimeError("the backend holds no engine driver (no _seam._driver)")
    out: dict[str, Any] = {}
    fields = getattr(drv, "fields", None) or {}
    for name in ("t2", "q2", "u10", "v10", "hfx", "lh", "qfx", "tsk", "pblh", "ust", "znt", "xland", "xice",
                 "snow", "snowh", "vegfra", "canwat", "grdflx", "ivgtyp", "isltyp", "tmn", "shdmax", "shdmin",
                 "landfrac", "swdown", "glw", "psfc", "sh2o",
                 # RRTMG / RTE+RRTMGP top and bottom fluxes, all-sky and clear-sky (physics_inventory
                 # RADIATION_BOUNDARY_FLUXES), held between radiation calls as GFS holds its fluxes
                 *(side + suffix for side in ("sw", "lw")
                   for suffix in ("upt", "uptc", "dnt", "dntc", "upb", "upbc", "dnb", "dnbc"))):
        if name in fields and fields[name] is not None:
            value = fields[name]
            if getattr(value, "size", 0) and value.size % max(1, value.shape[-1]) == 0 and value.ndim <= 3:
                out[name] = value.reshape(-1) if value.size == value.shape[-1] else value
    rad = getattr(drv, "radiation_flux_diagnostics", None)
    names = getattr(getattr(drv, "radiation_callable", None), "diagnostics", ()) or ()
    if rad is not None:
        for index, name in enumerate(names):
            out[name.lower()] = rad[index].reshape(-1)
    olr = getattr(drv, "olr", None)
    if olr is not None:
        out["olr"] = olr.reshape(-1)
    # every 2-D (column) value is one per column; drop anything else (3-D soil, layered)
    ncol = None
    for key in ("t2", "tsk", "hfx"):
        if key in out:
            ncol = int(out[key].size)
            break
    out = {k: v.reshape(-1) for k, v in out.items() if ncol is None or int(v.size) == ncol}
    # A gfs_v17 scheme publishes its diagnostics here by the table's source names (one mapping on the engine
    # driver); each fills its row with no change to this module.
    for key, value in (getattr(drv, "gfs_diagnostics", None) or {}).items():
        if value is not None:
            out[key] = value.reshape(-1) if value.ndim > 1 and value.size == value.shape[-1] else value
    precip = seam.accumulated_precipitation()
    for key, value in precip.items():
        out[key.lower()] = xp.asarray(value).reshape(-1)
    if "rainc" in out or "rainnc" in out:
        total = None
        for key in ("rainc", "rainnc"):
            if key in out:
                total = out[key].astype(xp.float64) if total is None else total + out[key]
        out["precip_total"] = total
    if "u10" in out and "v10" in out:
        out["wind10m"] = xp.sqrt(out["u10"] * out["u10"] + out["v10"] * out["v10"])
    return out


def for_arwen(cp: Any, *, n_cells: int, suite_enabled: bool | None = None) -> GfsHistory | None:
    if not enabled(suite_enabled):
        return None
    try:
        return GfsHistory(cp, n_cells=n_cells)
    except Exception as error:  # noqa: BLE001 -- an optional stream never stops the forecast
        print(f"gfs_history: not armed ({type(error).__name__}: {error})", file=sys.stderr, flush=True)
        return None


def update_from_backend(stream: GfsHistory, backend: Any, *, t_seconds: float, dt_seconds: float,
                        seed: bool = False) -> None:
    if stream.error is not None:
        return
    try:
        fields = step_fields(backend, stream.xp)
        if seed:
            stream.seed(fields, t_seconds=t_seconds)
        else:
            stream.update(fields, t_seconds=t_seconds, dt_seconds=dt_seconds)
    except Exception as error:  # noqa: BLE001
        stream.fail("step fields", error)


def export_stream(stream: GfsHistory) -> dict[str, Any] | None:
    """The stream's state for a checkpoint (None once the stream has stopped)."""
    if stream.error is not None:
        return None
    try:
        return stream.export_state()
    except Exception as error:  # noqa: BLE001 -- an optional stream never stops the forecast
        stream.fail("checkpoint", error)
        return None


def restore_stream(stream: GfsHistory | None, payload: Mapping[str, Any] | None) -> None:
    """At a resume, after the seed: continue the checkpointed buckets.

    THE BREAKAGE THIS PREVENTS (gfs_v17 restart check, 1 Dec 2026): a resumed run started every running average,
    extreme and bucket amount again at the resume, so its gfs-sfcf files after the resume differed from a run
    that went straight through (the averages, maxima, minima and bucket rates)."""
    if stream is None or stream.error is not None:
        return
    if payload is None:
        print("gfs_history: the checkpoint carries no GFS-format stream state (written before it was carried); "
              "its running averages and extremes start again at the resume", file=sys.stderr, flush=True)
        return
    try:
        stream.restore_state(payload)
    except Exception as error:  # noqa: BLE001
        stream.fail("resume", error)


# ------------------------------------------------------------------------------------------------------------
# frame-derived rows and the file

def frame_rows(arrays: Mapping[str, np.ndarray], zgrid: np.ndarray | None) -> dict[str, np.ndarray]:
    """Rows formed from the history frame's own state. Arrays are (nlev, ncell) / (ncell,) as the capture holds
    them; ``zgrid`` is (nlev+1, ncell) heights of the layer interfaces."""
    out: dict[str, np.ndarray] = {}
    a = {k: np.asarray(v) for k, v in arrays.items()}
    # GFS tracers are moist mass fractions q = r / (1 + r_v) of MPAS's dry mixing ratios r: the convention the
    # gfs_v17 driver's GFS state uses (woof.core.gfs_state, NOTES 03:11Z), so the file and the suite agree.
    water = [a[k].astype(np.float64) for k in ("qv", "qc", "qr", "qi", "qs", "qg") if k in a]
    qt = sum(water) if water else None
    moist = (1.0 + a["qv"].astype(np.float64)) if "qv" in a else None
    for src, name in (("u_zonal", "ugrd"), ("v_meridional", "vgrd"), ("cldfrac", "cld_amt"),
                      ("cldfrac", "cldfra"), ("refl10cm", "refl_10cm")):
        if src in a:
            out[name] = a[src]
    for src, name in (("qv", "spfh"), ("qc", "clwmr"), ("qi", "icmr"), ("qs", "snmr"), ("qr", "rwmr"),
                      ("qg", "grle"), ("ni", "nccice"), ("nr", "nconrd"), ("o3mr", "o3mr")):
        if src in a and moist is not None:
            out[name] = a[src] / moist
    if "theta" in a and "pressure" in a:
        out["tmp"] = a["theta"] * (a["pressure"] / P0) ** (RGAS / CP_AIR)
    if "w" in a:
        w = a["w"].astype(np.float64)
        out["dzdt"] = 0.5 * (w[:-1] + w[1:])
        if "rho" in a:
            rho_m = a["rho"] * ((1.0 + qt) if qt is not None else 1.0)
            out["omga"] = -GRAV * rho_m * out["dzdt"]
    if zgrid is not None:
        dz = np.diff(zgrid.astype(np.float64), axis=0)
        out["delz"] = -dz
        out["hgt_hyblev1"] = 0.5 * (zgrid[0] + zgrid[1])
        if "rho" in a:
            rho_m = a["rho"] * ((1.0 + qt) if qt is not None else 1.0)
            out["dpres"] = GRAV * rho_m * dz
            if "qv" in a:
                out["pwat"] = np.sum(a["rho"] * a["qv"] * dz, axis=0)
    for src, name in (("spfh", "spfh_hyblev1"), ("ugrd", "ugrd_hyblev1"), ("vgrd", "vgrd_hyblev1"),
                      ("tmp", "tmp_hyblev1")):
        if src in out:
            out[name] = out[src][0]
    if "ugrd" in out and "vgrd" in out and "u10" in a and "v10" in a:
        speed1 = np.hypot(out["ugrd"][0], out["vgrd"][0])
        out["f10m"] = np.where(speed1 > 0.0, np.hypot(a["u10"], a["v10"]) / np.where(speed1 > 0, speed1, 1.0), 1.0)
    for i in range(4):
        if "tslb" in a and a["tslb"].shape[0] > i:
            out[f"soilt{i + 1}"] = a["tslb"][i]
        if "smois" in a and a["smois"].shape[0] > i:
            out[f"soilw{i + 1}"] = a["smois"][i]
    if "smois" in a and a["smois"].shape[0] >= 4:
        out["soilm"] = sum(a["smois"][i].astype(np.float64) * SOIL_DZ[i] * 1000.0 for i in range(4))
    if "surface_pressure" in a:
        out["pressfc"] = a["surface_pressure"]
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def frame_rows_sliced(arrays: Mapping[str, np.ndarray], zgrid: np.ndarray | None, workers: int
                      ) -> dict[str, np.ndarray]:
    """:func:`frame_rows` on ``workers`` column slices at once, joined: the same words, every row being a function
    of its own column (NumPy runs each slice's arithmetic without the interpreter lock)."""
    lat_n = next((int(np.shape(v)[-1]) for v in arrays.values() if np.ndim(v) >= 1), 0)
    if workers <= 1 or lat_n < 2 * workers:
        return frame_rows(arrays, zgrid)
    from concurrent.futures import ThreadPoolExecutor
    edges = [lat_n * i // workers for i in range(workers + 1)]

    def part(i: int) -> dict[str, np.ndarray]:
        lo, hi = edges[i], edges[i + 1]
        sub = {k: np.asarray(v)[..., lo:hi] for k, v in arrays.items()
               if np.ndim(v) >= 1 and int(np.shape(v)[-1]) == lat_n}
        return frame_rows(sub, None if zgrid is None else zgrid[..., lo:hi])

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hex-gfs-rows") as pool:
        parts = list(pool.map(part, range(workers)))
    return {k: np.concatenate([p[k] for p in parts], axis=-1) for k in parts[0]}


def _row_workers() -> int:
    try:
        return max(1, min(16, len(os.sched_getaffinity(0))))
    except (AttributeError, OSError):
        return max(1, min(16, os.cpu_count() or 1))


def write_frame(path: Path, *, step_rows: Mapping[str, np.ndarray], arrays: Mapping[str, Any],
                zgrid: np.ndarray | None, lat: np.ndarray, lon: np.ndarray, ter: np.ndarray | None,
                xtime: str, lead_hours: float, table: Mapping[str, Any], found: Mapping[str, str],
                settings: Mapping[str, float], encode: bool = False,
                timings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write one ``gfs-sfcf`` frame; returns the receipt row (present / absent with owner).

    ``encode`` (the GFS writer process only, :func:`_serve`): every variable's chunks are compressed on every core
    by the history encoder (:mod:`woof.hex.history_deflate`), which puts the same bytes in the file HDF5's own zlib
    level 1 would; a variable the encoder does not take is written the plain way."""
    import netCDF4

    rows = [r for r in table["rows"] if not r["duplicate_of_earlier_line"]]
    rows_started = time.perf_counter()
    # in the writer process the rows are formed on every core (column slices, the same words)
    values: dict[str, np.ndarray] = dict(frame_rows_sliced(arrays, zgrid, _row_workers()) if encode
                                         else frame_rows(arrays, zgrid))
    if ter is not None:
        values.setdefault("hgtsfc", np.asarray(ter, dtype=np.float32))
        values.setdefault("orog", np.asarray(ter, dtype=np.float32))
    for key in ("snow", "snowh", "xice"):
        if key in arrays:
            name = {"snow": "weasd", "snowh": "snod", "xice": "icec"}[key]
            values.setdefault(name, np.asarray(arrays[key], dtype=np.float32))
    values.update(step_rows)        # the step-folded rows win (they are the per-step values)
    # The frame's own words win for the instantaneous rows it carries: bitwise the step fields after the first
    # step (measured on the 60 km 24 h set), and at f000 only the frame holds them (the history takes the first
    # physics call's surface diagnostics while the driver's surface fields are still unset).
    for name, src in FRAME_INST.items():
        if src in arrays:
            values[name] = np.asarray(arrays[src], dtype=np.float32)
    if "q2" in arrays:
        q2 = np.asarray(arrays["q2"], dtype=np.float64)
        values["spfh2m"] = (q2 / (1.0 + q2)).astype(np.float32)
    if lead_hours == 0.0:
        # f000: the extremes of a window that has not begun are the frame's own values
        for name, src in (("tmax_max2m", "tmp2m"), ("tmin_min2m", "tmp2m"), ("spfhmax_max2m", "spfh2m"),
                          ("spfhmin_min2m", "spfh2m"), ("u10m_max", "ugrd10m"), ("v10m_max", "vgrd10m")):
            if src in values:
                values[name] = values[src]
        if "ugrd10m" in values and "vgrd10m" in values:
            values["wind10m_max"] = np.hypot(values["ugrd10m"], values["vgrd10m"]).astype(np.float32)
    if timings is not None:
        timings["frame_rows_seconds"] = round(time.perf_counter() - rows_started, 4)
    file_started = time.perf_counter()
    ncell = int(np.asarray(lat).size)
    present, absent = [], []
    tmp = Path(str(path) + ".part")
    nlev = next((v.shape[0] for v in values.values() if v.ndim == 2), None)
    from . import turbo_controls as _tc
    _fast_io = bool(encode and _tc.fast_io_enabled())
    with _WRITE_LOCK, _encoder_session(encode, ncell=ncell, nlev=nlev, fast_io=_fast_io) as session:
        if session is not None and timings is not None:
            timings["encoder"] = session
        if _fast_io and session is not None:
            from . import history_encode as _he
            _act = _he.active()
            if _act is not None:
                for _row in rows:
                    _d = values.get(_row["name"])
                    if _d is None:
                        continue
                    _a = np.ascontiguousarray(_d, dtype=np.float32)
                    if _a.ndim == 1 and _a.size == ncell:
                        _act.prefetch(_row["name"], _a, ("Time", "nCells"), transposed=False)
                    elif _a.ndim == 2:
                        _act.prefetch(_row["name"], _a, ("Time", "nCells", "nVertLevels"), transposed=True)
        ds = netCDF4.Dataset(tmp, "w", format="NETCDF4")
        try:
            ds.createDimension("Time", None)
            ds.createDimension("nCells", ncell)
            ds.createDimension("StrLen", 64)
            if nlev is not None:
                ds.createDimension("nVertLevels", nlev)
            xt = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
            xt[0, :] = netCDF4.stringtochar(np.array([xtime.ljust(64)], dtype="S64"))[0]
            for name, data in (("latCell", lat), ("lonCell", lon)):
                v = ds.createVariable(name, "f8", ("nCells",))
                v[:] = np.asarray(data, dtype=np.float64)
                v.units = "rad"
            for row in rows:
                name = row["name"]
                data = values.get(name)
                if data is None:
                    absent.append({"line": row["line"], "name": name, "owner": row["owner"],
                                   "why": "no producer in this run" if row["sources"] else "no producer in the engine yet"})
                    continue
                data = np.asarray(data, dtype=np.float32)
                if data.ndim == 1:
                    if data.size != ncell:
                        absent.append({"line": row["line"], "name": name, "owner": row["owner"],
                                       "why": f"size {data.size} != nCells {ncell}"})
                        continue
                    v = ds.createVariable(name, "f4", ("Time", "nCells"), zlib=True, complevel=1)
                    if not _encoded(v, data[None, :]):
                        v[0, :] = data
                else:
                    v = ds.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"), zlib=True, complevel=1)
                    if not _encoded(v, data.T[None]):
                        v[0, :, :] = data.T
                v.units = row["units"]
                v.long_name = row["long_name"]
                v.gfs_time_operation = row["op"] + ("" if row["reset"] == "none" else f" ({row['reset']})")
                v.gfs_diag_table_line = int(row["line"])
                v.gfs_level = row["level"]
                v.source = found.get(name, "frame state")
                present.append(name)
            ds.title = "GFS v17 history stream (gfs-sfcf) of a woof hex forecast"
            ds.gfs_diag_table = table["authority"]["diag_table"]
            ds.fhzero = float(settings["fhzero_hours"])
            ds.fhzero_b = float(settings["fhzero_b_hours"])
            ds.forecast_hour = float(lead_hours)
            ds.gfs_absent = "; ".join(f"{a['name']} (line {a['line']}, {a['owner']})" for a in absent)
        finally:
            ds.close()
        os.replace(tmp, path)
    if timings is not None:
        timings["file_seconds"] = round(time.perf_counter() - file_started, 4)
    return {"schema": SCHEMA, "file": str(path), "present": present, "absent": absent,
            "lines_total": len(table["rows"]), "names_total": len(rows)}


@contextlib.contextmanager
def _encoder_session(encode: bool, *, ncell: int = 0, nlev: int | None = None, fast_io: bool = False):
    """The history encoder's session around one file, in the GFS writer process only (it swaps HDF5's filter
    entries for the process, so it is never opened in the forecast process); None where it is not engaged."""
    if not encode:
        yield None
        return
    from . import history_deflate, history_compression
    if not history_deflate.prepare().get("engaged"):
        yield None
        return
    layouts = None
    codec = "deflate"
    if fast_io and ncell > 0:
        lengths = {"Time": 1, "nCells": ncell}
        dims_list = [("Time", "nCells")]
        if nlev is not None and nlev > 0:
            lengths["nVertLevels"] = int(nlev)
            dims_list.append(("Time", "nCells", "nVertLevels"))
        layouts = history_deflate._layout(lengths, dims_list)
        codec = history_compression.history_codec()
        if not (os.environ.get(history_compression.CODEC_ENVIRONMENT, "") or "").strip():
            codec = "deflate-fast"
    with history_deflate.encoder(layouts, codec) as stats:
        yield stats if stats.get("engaged", True) is not False else None


def _encoded(variable: Any, payload: np.ndarray) -> bool:
    """True when the open encoder session wrote ``variable`` (``payload`` is its whole (Time=1, ...) value)."""
    from . import history_encode
    session = history_encode.active()
    return bool(session is not None and session.write(variable, payload))


# ------------------------------------------------------------------------------------------------------------
# the forecast driver's two calls

def arwen_geometry(mesh: Any, driver: Any, cp: Any) -> dict[str, Any]:
    """Host copies, once: latCell/lonCell (rad), terrain, and the interface heights (nlev+1, ncell)."""

    def member(name):
        arrays = getattr(mesh, "arrays", None)
        if isinstance(arrays, Mapping) and name in arrays:
            return arrays[name]
        return getattr(mesh, name, None)

    def host(value):
        if value is None:
            return None
        try:
            if isinstance(value, cp.ndarray):
                return cp.asnumpy(value)
        except Exception:  # noqa: BLE001
            pass
        return np.asarray(value)

    zgrid = None
    try:
        zgrid = host(driver.atmosphere.vertical.zgrid)
    except Exception:  # noqa: BLE001
        zgrid = host(member("zgrid"))
    lat = host(member("latCell")).reshape(-1)
    n = lat.size
    if zgrid is not None:
        zgrid = np.asarray(zgrid, dtype=np.float64)
        if zgrid.shape[-1] != n and zgrid.shape[0] == n:
            zgrid = zgrid.T
        zgrid = zgrid[..., :n]
    ter = zgrid[0] if zgrid is not None else host(member("ter"))
    return {"lat": lat, "lon": host(member("lonCell")).reshape(-1)[:n], "zgrid": zgrid, "ter": ter}


def finish_frame(stream: GfsHistory | None, receipts: dict, output_root: Path, label: str, step: int,
                 dt_seconds: float, rows: Mapping[str, np.ndarray], arrays: Mapping[str, Any],
                 geometry: Mapping[str, Any] | None) -> None:
    """Write ``gfs-sfcf.<label>.nc`` for one finished history frame and refresh the run's receipt."""
    if stream is None or stream.error is not None or geometry is None:
        return
    try:
        day, clock = label.split("_", 1)
        receipts[str(step)] = write_frame(
            Path(output_root) / f"gfs-sfcf.{label}.nc", step_rows=rows, arrays=arrays, zgrid=geometry["zgrid"],
            lat=geometry["lat"], lon=geometry["lon"], ter=geometry["ter"], xtime=f"{day}_{clock.replace('.', ':')}",
            lead_hours=step * dt_seconds / 3600.0, table=stream.table, found=stream.found, settings=stream.settings)
        last = receipts[str(step)]
        Path(output_root, "gfs-history-receipt.json").write_text(json.dumps({
            "schema": SCHEMA, "settings": stream.settings, "steps_folded": stream.steps,
            "sources": stream.found, "frames": {k: v["file"] for k, v in receipts.items()},
            "last_frame": last}, indent=1))
    except Exception as error:  # noqa: BLE001
        stream.fail("write", error)


# ------------------------------------------------------------------------------------------------------------
# output off the forecast thread: the rows leave the card in one copy, the file is written in a writer process
#
# THE COST THIS REMOVES (60 km L55 gfs_v17 24 h on a 96 GB workstation card, 1 Dec 2026): written on the capture thread, a
# gfs-sfcf frame took 9-11 s (HDF5's zlib on one core for ~20 3-D fields, the frame-derived rows in NumPy), longer
# than the 7 s of stepping between hourly frames, so every capture waited ~5 s for the previous frame and the forecast
# ran at 12.2 s a forecast hour instead of 7.

#: The history-frame arrays a gfs-sfcf file reads (frame_rows and write_frame), handed over by reference.
FRAME_SOURCES = tuple(dict.fromkeys((
    "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "o3mr", "u_zonal", "v_meridional", "cldfrac", "refl10cm",
    "theta", "pressure", "w", "rho", "tslb", "smois", "surface_pressure", "u10", "v10", "q2", "snow", "snowh", "xice",
    *FRAME_INST.values())))


class PendingRows:
    """A frame's surface rows on their way to the host: one queued copy and its event (no sync at the capture)."""

    def __init__(self, transfer: Any, names: list[str], host: np.ndarray, short: Mapping[str, np.ndarray]) -> None:
        self.transfer, self.names, self.host, self.short = transfer, names, host, short

    def result(self) -> dict[str, np.ndarray]:
        self.transfer.wait()
        return rows_from_block(self.names, self.host, self.short)


def take_frame(stream: GfsHistory, t_seconds: float) -> Any:
    """At a capture, on the forecast thread: the rows formed on the card and their one copy queued on the producer
    stream (:class:`woof.hex.snapshot_transfer.SnapshotTransfer`); ``.result()`` on the capture worker gives the
    host rows.  NumPy (the unit tests): the host rows at once."""
    if stream.xp is np:
        return stream.take(t_seconds)[0]
    from .snapshot_transfer import SnapshotTransfer
    names, block, short = stream.take_device(t_seconds)
    transfer = SnapshotTransfer(stream.xp)
    host = transfer.download(block)
    transfer.seal()
    return PendingRows(transfer, names, host, short)


def frame_job(stream: GfsHistory, output_root: Path, label: str, step: int, dt_seconds: float,
              rows: Mapping[str, np.ndarray], arrays: Mapping[str, Any], geometry: Mapping[str, Any]) -> dict[str, Any]:
    """Everything one gfs-sfcf file needs: the rows, the history frame's own host arrays (the same buffers the
    history writer gets: nothing is copied from the card twice) and the stream's state at this frame."""
    day, clock = label.split("_", 1)
    return {"path": str(Path(output_root) / f"gfs-sfcf.{label}.nc"), "step": int(step), "rows": dict(rows),
            "arrays": {k: arrays[k] for k in FRAME_SOURCES if k in arrays},
            "xtime": f"{day}_{clock.replace('.', ':')}", "lead_hours": step * dt_seconds / 3600.0,
            "found": dict(stream.found), "settings": dict(stream.settings), "steps": int(stream.steps)}


def write_job(job: Mapping[str, Any], static: Mapping[str, Any], *, encode: bool) -> dict[str, Any]:
    """Write one job's file; ``static`` holds the geometry and the table (sent once)."""
    geometry, table = static["geometry"], static["table"]
    timings: dict[str, Any] = {}
    started = time.perf_counter()
    receipt = write_frame(Path(job["path"]), step_rows=job["rows"], arrays=job["arrays"], zgrid=geometry["zgrid"],
                          lat=geometry["lat"], lon=geometry["lon"], ter=geometry["ter"], xtime=job["xtime"],
                          lead_hours=job["lead_hours"], table=table, found=job["found"], settings=job["settings"],
                          encode=encode, timings=timings)
    timings["seconds"] = round(time.perf_counter() - started, 4)
    encoder = timings.pop("encoder", None)
    timings["encoded"] = bool(encoder)
    if encoder:
        timings["encode_seconds"] = (encoder.get("encode_stats") or {}).get("totals", {}).get("codec_seconds")
    return {"receipt": receipt, "timings": timings}


def write_receipt(output_root: Path, stream_settings: Mapping[str, Any], job: Mapping[str, Any],
                  receipts: Mapping[str, Any]) -> None:
    last = receipts[str(job["step"])]
    Path(output_root, "gfs-history-receipt.json").write_text(json.dumps({
        "schema": SCHEMA, "settings": stream_settings, "steps_folded": job["steps"],
        "sources": job["found"], "frames": {k: v["file"] for k, v in receipts.items()},
        "last_frame": last}, indent=1))


class GfsWriter:
    """One writer process for the gfs-sfcf files (its own process: the history encoder it engages swaps HDF5's
    filter entries process-wide, and no forecast-process thread then holds the interpreter for the file).
    ``submit`` returns at once unless two frames are already waiting.  A writer that fails writes the frame on
    its pump thread, the plain way (still off the forecast thread)."""

    def __init__(self, stream: GfsHistory, receipts: dict, geometry: Mapping[str, Any], output_root: Path,
                 *, max_pending: int = 2) -> None:
        self.stream, self.receipts, self.output_root = stream, receipts, Path(output_root)
        self.static = {"geometry": dict(geometry), "table": stream.table}
        self.max_pending = max(1, int(max_pending))
        self.rows: list[dict[str, Any]] = []
        self.wait_seconds = 0.0
        self.broken: str | None = None
        self.ready: dict[str, Any] = {}
        self._sent_static = False
        self._queue: collections.deque = collections.deque()
        self._pending = 0
        self._cv = threading.Condition()
        self._closed = False
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            [p for p in sys.path if p] + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else []))
        try:
            self._child = subprocess.Popen([sys.executable, "-m", "woof.hex.gfs_history"], stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE, env=environment, close_fds=True)
            self.ready = pickle.load(self._child.stdout)
        except Exception as error:  # noqa: BLE001 - the pump writes in process
            self._child = None
            self.broken = f"writer process did not start: {type(error).__name__}: {error}"
        self._pump = threading.Thread(target=self._run, name="hex-gfs-writer", daemon=True)
        self._pump.start()

    def submit(self, job: dict[str, Any]) -> None:
        mark = time.perf_counter()
        with self._cv:
            if self._closed:
                raise RuntimeError("the GFS writer is closed; a gfs-sfcf frame would be left unwritten")
            while self._pending >= self.max_pending:
                self._cv.wait()
            self._pending += 1
            self._queue.append(job)
            self._cv.notify_all()
        self.wait_seconds += time.perf_counter() - mark

    def close(self) -> dict[str, Any]:
        with self._cv:
            if not self._closed:
                self._closed = True
                self._queue.append(None)
                self._cv.notify_all()
        self._pump.join()
        return self.receipt()

    def receipt(self) -> dict[str, Any]:
        return {"mode": "writer process" if self.broken is None else f"in process ({self.broken})",
                "ready": self.ready, "capture_wait_seconds": round(self.wait_seconds, 4), "frames": list(self.rows)}

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._queue:
                    self._cv.wait()
                job = self._queue.popleft()
            if job is None:
                break
            try:
                self._write(job)
            except Exception as error:  # noqa: BLE001 - an optional stream never stops the forecast
                self.stream.fail("write", error)
            finally:
                with self._cv:
                    self._pending -= 1
                    self._cv.notify_all()
        if self._child is not None:
            try:
                self._child.stdin.close()  # type: ignore[union-attr]
                self._child.wait(timeout=60)
            except Exception:  # noqa: BLE001
                self._child.kill()

    def _write(self, job: dict[str, Any]) -> None:
        from . import history_spool
        started = time.perf_counter()
        reply = None
        if self.broken is None and self._child is not None:
            request = dict(job)
            if not self._sent_static:
                request["static"] = self.static
            spool = Path(os.environ.get("WOOF_HEX_HISTORY_SPOOL", self.output_root))
            try:
                with tempfile.TemporaryDirectory(prefix="hex-gfs-", dir=spool) as work:
                    payload = Path(work) / "frame.pkl"
                    history_spool.dump_payload(request, payload)
                    pickle.dump({"payload": str(payload)}, self._child.stdin, protocol=5)  # type: ignore[arg-type]
                    self._child.stdin.flush()  # type: ignore[union-attr]
                    reply = pickle.load(self._child.stdout)  # type: ignore[arg-type]
                self._sent_static = True
            except Exception as error:  # noqa: BLE001
                self.broken = f"{type(error).__name__}: {error}"
                reply = None
            if reply is not None and "error" in reply:
                self.broken = reply["error"]
                reply = None
        how = "writer process"
        if reply is None:
            how = "pump thread (writer failed)"
            reply = write_job(job, self.static, encode=False)
        self.receipts[str(job["step"])] = reply["receipt"]
        write_receipt(self.output_root, self.stream.settings, job, self.receipts)
        self.rows.append({"file": Path(job["path"]).name, "how": how, **reply["timings"],
                          "handoff_seconds": round(time.perf_counter() - started, 4)})


def open_writer(stream: GfsHistory | None, receipts: dict, geometry: Mapping[str, Any] | None,
                output_root: Path) -> GfsWriter | None:
    """The GFS writer process for an armed stream (None: the stream is off, or ``WOOF_HEX_GFS_WRITER=off``, which
    writes each frame on the capture thread as before)."""
    if stream is None or geometry is None or stream.xp is np:
        return None
    if os.environ.get("WOOF_HEX_GFS_WRITER", "on").strip().lower() in ("off", "0", "no", "false"):
        return None
    return GfsWriter(stream, receipts, geometry, output_root)


def _serve() -> int:
    """The GFS writer process: one request per frame on stdin (a spooled payload), one reply on stdout."""
    from . import history_deflate, history_spool, time_ledger
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr   # a print here must not corrupt the reply stream
    deflate = history_deflate.prepare()
    pickle.dump({"pid": os.getpid(), "encoder": deflate}, stdout, protocol=5)
    stdout.flush()
    static: dict[str, Any] = {}
    while True:
        try:
            request = pickle.load(stdin)
        except EOFError:
            return 0
        root = None
        try:
            job = history_spool.load_payload(Path(request["payload"]))
            static.update(job.pop("static", {}) or {})
            root = Path(job["path"]).parent
            time_ledger.emit("forecast.output.gfs", "begin", root=root, attrs={"file": Path(job["path"]).name})
            reply = write_job(job, static, encode=True)
        except Exception:  # noqa: BLE001 - the pump writes the frame itself
            reply = {"error": traceback.format_exc()}
        finally:
            if root is not None:
                time_ledger.emit("forecast.output.gfs", "end", root=root, attrs={"file": Path(job["path"]).name})
        pickle.dump(reply, stdout, protocol=5)
        stdout.flush()
        del request


if __name__ == "__main__":
    raise SystemExit(_serve())
