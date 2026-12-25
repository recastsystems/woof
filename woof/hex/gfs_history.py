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

from .netcdf_lock import NETCDF

ENV = "WOOF_HEX_GFS_HISTORY"
TABLE_PATH = Path(__file__).with_name("data") / "gfs-v17-history.v1.json"
SCHEMA = "gpuwm-hex.gfs-history-receipt/v1"
#: the stream's running state in a forecast checkpoint (``checkpoint[CHECKPOINT_KEY]``)
CHECKPOINT_KEY = "gfs_history"
STATE_SCHEMA = "gpuwm-hex.gfs-history-state/v1"
GRAV = 9.80616          # MPAS gravity (mpas_constants)
RGAS, CP_AIR, P0 = 287.0, 1004.5, 1.0e5   # mpas_constants: cp = 7/2 rgas
SOIL_DZ = (0.1, 0.3, 0.6, 1.0)   # Noah / Noah-MP 4-layer thicknesses (m)

_WRITE_LOCK = threading.Lock()

#: Instantaneous rows the history frame carries itself: GFS name -> our history name.
FRAME_INST = {"tmp2m": "t2", "ugrd10m": "u10", "vgrd10m": "v10", "tmpsfc": "tsk", "hpbl": "pblh", "shtfl": "hfx",
              "lhtfl": "lh", "dswrf": "swdown", "dlwrf": "glw", "weasd": "snow", "snod": "snowh", "icec": "xice"}


#: Sources a coupled ocean publishes through ``seam.gfs_diagnostics`` (:mod:`woof.hex.ocean_coupled`, mEVP sea ice on
#: the gfs_v17 route): the ice concentration and thickness the GFS physics ran on.  A row filled from one of them is
#: not replaced by the history frame's own ``xice``, which on that route was the start's analysis ice; with mEVP the
#: coupling now writes the same ice into ``xice``, so the two files of one frame show one cover.
#: THE BREAKAGE THIS PREVENTS (0.7.6 fold B, coupled 120 km gfs_v17 + mEVP): gfs-sfcf ``icec`` kept the static
#: analysis ice at every hour while the physics ran on the coupled ice, and ``icetk`` was absent.
COUPLED_ICE_SOURCES = frozenset(("coupled_sea_ice_fraction", "coupled_sea_ice_thickness"))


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


_FOLD_KERNELS: dict[int, Any] = {}
_FOLD_SOURCE = r"""
extern "C" __global__ void gfs_history_fold_f32(
    const unsigned long long* __restrict__ ave_src, const unsigned long long* __restrict__ ave_dst, const int n_ave,
    const unsigned long long* __restrict__ init_src, const unsigned long long* __restrict__ init_dst, const int n_init,
    const unsigned long long* __restrict__ max_src, const unsigned long long* __restrict__ max_dst, const int n_max,
    const unsigned long long* __restrict__ min_src, const unsigned long long* __restrict__ min_dst, const int n_min,
    const unsigned long long* __restrict__ copy_src, const unsigned long long* __restrict__ copy_dst, const int n_copy,
    const float* __restrict__ u10, const float* __restrict__ v10, float* __restrict__ wmax,
    float* __restrict__ umax, float* __restrict__ vmax, const int wind_mode, const float dt, const int n)
{
    const int i = (int)((long long)blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    for (int j = 0; j < n_ave; ++j) {
        float* d = reinterpret_cast<float*>(ave_dst[j]);
        d[i] = fmaf(reinterpret_cast<const float*>(ave_src[j])[i], dt, d[i]);
    }
    for (int j = 0; j < n_init; ++j)
        reinterpret_cast<float*>(init_dst[j])[i] = reinterpret_cast<const float*>(init_src[j])[i] * dt;
    for (int j = 0; j < n_max; ++j) {
        const float s = reinterpret_cast<const float*>(max_src[j])[i];
        float* d = reinterpret_cast<float*>(max_dst[j]);
        if (s > d[i] || isnan(s)) d[i] = s;
    }
    for (int j = 0; j < n_min; ++j) {
        const float s = reinterpret_cast<const float*>(min_src[j])[i];
        float* d = reinterpret_cast<float*>(min_dst[j]);
        if (s < d[i] || isnan(s)) d[i] = s;
    }
    for (int j = 0; j < n_copy; ++j)
        reinterpret_cast<float*>(copy_dst[j])[i] = reinterpret_cast<const float*>(copy_src[j])[i];
    if (wind_mode > 0) {
        const float u = u10[i], v = v10[i];
        const float speed = sqrtf(u * u + v * v);
        if (wind_mode == 1 || speed > wmax[i]) { wmax[i] = speed; umax[i] = u; vmax[i] = v; }
    }
}
"""


def _fold_binary32(stream: "GfsHistory", fields: Mapping[str, Any], dt: float) -> set[str]:
    """The experimental WOOF_HEX_FAST_GFS_FOLD: one binary32 kernel a step folds every averaged, extreme and 10 m
    wind-maximum row whose field is a C-ordered float32 array on the card, where the default folds each row with its
    own CuPy launches and keeps the averages in binary64 (about 90 launches a step at 60 km). Returns the rows it
    folded; the caller folds the rest as before."""
    xp, n = stream.xp, int(stream.n)
    from . import turbo_controls as _tc

    def plain(a: Any) -> bool:
        return a is not None and a.dtype == xp.float32 and a.flags.c_contiguous and int(a.size) == n

    lists: dict[str, list[int]] = {k: [] for k in ("ave_s", "ave_d", "init_s", "init_d", "max_s", "max_d", "min_s",
                                                    "min_d", "copy_s", "copy_d")}
    folded: set[str] = set()
    wind_mode, wind = 0, None
    for row in stream.rows:
        op, name = row["op"], row["name"]
        if op not in ("ave", "max", "min"):
            continue
        _src, value = stream._pick(row, fields)
        if _src is None:
            continue
        if name in ("u10m_max", "v10m_max"):
            continue
        if name == "wind10m_max":
            u, v = fields.get("u10"), fields.get("v10")
            have = stream.ext.get(name)
            if plain(u) and plain(v) and (have is None or plain(have)):
                if have is None:
                    stream.ext[name] = xp.empty(n, dtype=xp.float32)
                    stream.wind_at_max = {"u10m_max": xp.empty(n, dtype=xp.float32),
                                          "v10m_max": xp.empty(n, dtype=xp.float32)}
                    wind_mode = 1
                else:
                    wind_mode = 2
                wind = (u, v, stream.ext[name], stream.wind_at_max["u10m_max"], stream.wind_at_max["v10m_max"])
                stream.found["u10m_max"] = stream.found["v10m_max"] = "u10,v10 at the hourly maximum speed"
                folded.add(name)
            continue
        if not plain(value):
            continue
        store = stream.ave if op == "ave" else stream.ext
        have = store.get(name)
        if have is None:
            store[name] = dst = xp.empty(n, dtype=xp.float32)
            kind = "init" if op == "ave" else "copy"
        elif plain(have):
            dst, kind = have, {"ave": "ave", "max": "max", "min": "min"}[op]
        else:
            continue          # a binary64 sum from before (a restart): kept as it was
        lists[kind + "_s"].append(int(value.data.ptr))
        lists[kind + "_d"].append(int(dst.data.ptr))
        folded.add(name)
    if not folded:
        return folded
    dev = int(xp.cuda.runtime.getDevice())
    kernel = _FOLD_KERNELS.get(dev)
    if kernel is None:
        kernel = _FOLD_KERNELS[dev] = xp.RawModule(code=_FOLD_SOURCE).get_function("gfs_history_fold_f32")
    empty = _tc.cached_uint64_table(xp, (0,))
    table = lambda key: _tc.cached_uint64_table(xp, lists[key]) if lists[key] else empty    # noqa: E731
    zero = _tc.cached_zero_plane(xp, (1,))
    u, v, wmax, umax, vmax = wind if wind is not None else (zero,) * 5
    args = []
    for kind in ("ave", "init", "max", "min", "copy"):
        args += [table(kind + "_s"), table(kind + "_d"), np.int32(len(lists[kind + "_s"]))]
    kernel(((n + 255) // 256,), (256,), (*args, u, v, wmax, umax, vmax, np.int32(wind_mode), np.float32(dt),
                                         np.int32(n)))
    return folded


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
        from . import turbo_controls as _tc
        folded = _fold_binary32(self, fields, dt) if (xp is not np and _tc.fast_gfs_fold_enabled()) else set()
        for row in self.rows:
            op = row["op"]
            if op not in ("ave", "max", "min"):
                continue
            src, value = self._pick(row, fields)
            if src is None:
                continue
            self.found[row["name"]] = src
            name = row["name"]
            if name in folded:
                continue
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
            self.base[reset] = {k: fields[k].copy() for k in ("precip_total", "rainc", "rainnc", "snownc", "graupelnc",
                                                              "sfcrunoff", "runoff_total") if k in fields}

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
        if "gfs_sea_land_ice_mask" in f:
            out["land"] = f["gfs_sea_land_ice_mask"]
            self.found["land"] = "the suite's sea-land-ice mask"
        elif "xland" in f:
            land = xp.where(f["xland"] < 1.5, 1.0, 0.0)
            ice_key = "coupled_sea_ice_fraction" if "coupled_sea_ice_fraction" in f else "xice"
            if ice_key in f:
                land = xp.where(f[ice_key] >= 0.15, 2.0, land)
            out["land"] = land
            self.found["land"] = f"xland, {ice_key} (min_seaice 0.15)"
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

#: Engine-driver fields the gfs_v17 physics group never writes: on that route they keep the ArWen surface driver's
#: launch fill (zeros, and shdmax 90 / shdmin 10), so a row reading them would carry a placeholder, not the suite's
#: value.  On the gfs_v17 route step_fields leaves them out, so each row falls through to the next source the suite
#: does publish (ulwrf_avetoa to olr, dswrf and dlwrf to swdown and glw) or is left out of the file and named in
#: ``gfs_absent``.  A gfs_v17 scheme that does produce one publishes it through ``seam.gfs_diagnostics`` (hex's
#: seam, not woof's driver, whose restart manifest refuses an unclassified attribute), which still fills its row.
#: THE BREAKAGE THIS PREVENTS (woof hex 0.7.6 user walk, 60 km global gfs_v17 from GFS): gfs-sfcf files carried 21
#: all-zero fields at every hour (ulwrf_avetoa 0 while the history olr read 78-409 W/m2, every radiation mean, the
#: clear-sky fluxes, gflux, albdo_ave, cnwat) and shdmax 90 / shdmin 10 in every cell.
GFS_V17_UNPUBLISHED = frozenset(("qfx", "canwat", "grdflx", "shdmax", "shdmin",
                                 *(side + suffix for side in ("sw", "lw")
                                   for suffix in ("upt", "uptc", "dnt", "dntc", "upb", "upbc", "dnb", "dnbc"))))


#: The land classes and the sea-land-ice mask the gfs_v17 physics runs on, by our names: the suite's field and the
#: start file's.  The driver's ivgtyp / isltyp / xland are the WPS ones of the static file; a start from GFS files
#: carries GFS's own, and those are what the surface physics of this suite reads.
#: THE BREAKAGE THIS PREVENTS (woof hex to 0.7.14): gfs-sfcf wrote WPS's soil type as sotyp beside a forecast that ran
#: on GFS's, so the file named another soil than the one its evaporation came from; and on the 60 km globe (GFS 19 Jan
#: 2025 12Z) 376 cells the suite runs as water were land in the file, 209 more were ice.
GFS_V17_LAND_CLASSES = {"ivgtyp": ("vegetation_type_classification", "gfs_vtype"),
                        "isltyp": ("soil_type_classification", "gfs_stype"),
                        "gfs_sea_land_ice_mask": ("area_type", "gfs_slmsk")}


def _gfs_v17_land(seam: Any, xp: Any, ncol: int | None) -> dict[str, Any]:
    """The suite's own classes and mask; from its start file until its first step has bound the fields."""
    suite = getattr(getattr(seam, "_gfs_host", None), "f", None)
    if suite is not None:
        return {ours: suite[field].reshape(-1) for ours, (field, _) in GFS_V17_LAND_CLASSES.items() if field in suite}
    args = getattr(seam, "_gfs_args", None) or {}
    if not args.get("start_file"):
        return {}
    from netCDF4 import Dataset
    from woof.io.netcdf_serialization import netcdf4_session
    out, cells = {}, args.get("cells")
    with NETCDF, netcdf4_session(), Dataset(args["start_file"]) as d:   # beside the forecast thread's own files
        d.set_auto_mask(False)
        for ours, (_, name) in GFS_V17_LAND_CLASSES.items():
            if name in d.variables:
                value = np.asarray(d.variables[name][...], dtype=np.float32).reshape(-1)
                out[ours] = xp.asarray(value[:ncol] if cells is None else value[np.asarray(cells).reshape(-1)])
    return out


def step_fields(backend: Any, xp: Any) -> dict[str, Any]:
    """The committed fields of the step that just ended, by our names, as device views (no copies, no sync)."""
    seam = getattr(backend, "_seam", None)
    drv = getattr(seam, "_driver", None)
    if drv is None:
        raise RuntimeError("the backend holds no engine driver (no _seam._driver)")
    out: dict[str, Any] = {}
    fields = getattr(drv, "fields", None) or {}
    from .cuda_arwen_physics_v841 import unheld_land_fields
    skip = GFS_V17_UNPUBLISHED if getattr(seam, "gfs_physics_group", False) else frozenset()
    skip |= unheld_land_fields(seam, 4) & {"sfcrunoff", "udrunoff"}
    for name in ("t2", "q2", "u10", "v10", "hfx", "lh", "qfx", "tsk", "pblh", "ust", "znt", "xland", "xice",
                 "snow", "snowh", "vegfra", "canwat", "grdflx", "ivgtyp", "isltyp", "tmn", "shdmax", "shdmin",
                 "landfrac", "swdown", "glw", "psfc", "sh2o", "sfcrunoff", "udrunoff",
                 # RRTMG / RTE+RRTMGP top and bottom fluxes, all-sky and clear-sky (physics_inventory
                 # RADIATION_BOUNDARY_FLUXES), held between radiation calls as GFS holds its fluxes
                 *(side + suffix for side in ("sw", "lw")
                   for suffix in ("upt", "uptc", "dnt", "dntc", "upb", "upbc", "dnb", "dnbc"))):
        if name in fields and fields[name] is not None and name not in skip:
            value = fields[name]
            if getattr(value, "size", 0) and value.size % max(1, value.shape[-1]) == 0 and value.ndim <= 3:
                out[name] = value.reshape(-1) if value.size == value.shape[-1] else value
    rad = getattr(drv, "radiation_flux_diagnostics", None)
    names = getattr(getattr(drv, "radiation_callable", None), "diagnostics", ()) or ()
    if rad is not None:
        for index, name in enumerate(names):
            if name.lower() not in skip:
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
    if getattr(seam, "gfs_physics_group", False):
        out.update(_gfs_v17_land(seam, xp, ncol))
    # A gfs_v17 scheme publishes its diagnostics here by the table's source names (one mapping on hex's seam,
    # not on woof's driver); each fills its row with no change to this module.
    for key, value in (getattr(seam, "gfs_diagnostics", None) or {}).items():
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
    if "sfcrunoff" in out and "udrunoff" in out:
        out["runoff_total"] = out["sfcrunoff"].astype(xp.float64) + out["udrunoff"]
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
        out["hgt_hyblev1"] = 0.5 * dz[0]                   # above the ground, as GFS writes it (zlvl), not above the sea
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
        if src in arrays and found.get(name) not in COUPLED_ICE_SOURCES:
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
    # NETCDF: when the writer process is gone this runs on the pump thread, beside the forecast thread's own files.
    with _WRITE_LOCK, NETCDF, _encoder_session(encode, ncell=ncell, nlev=nlev, fast_io=_fast_io) as session:
        if session is not None and timings is not None:
            timings["encoder"] = session
        from . import history_encode as _he
        active = _he.active() if session is not None else None
        if _fast_io and active is not None:
            prefetch_rows(active, rows, values, ncell)
        # As write_snapshot_netcdf does: after each definition the chunks the previous variable left in HDF5's cache
        # go in (flush_point), and before the file closes the last variable's (settle). THE BREAKAGE THIS PREVENTS
        # (60 km L127, published 0.7.5): a variable whose last chunks wait for the next definition stopped the next
        # variable's write ("cached chunks were never flushed"), and the GFS writer process gave up for the run.
        flush = active.flush_point if active is not None else (lambda: None)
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
                    flush()
                    _row_attributes(v, row, found)
                    if not _encoded(v, data[None, :]):
                        v[0, :] = data
                else:
                    v = ds.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"), zlib=True, complevel=1)
                    flush()
                    _row_attributes(v, row, found)
                    if not _encoded(v, data.T[None]):
                        v[0, :, :] = data.T
                present.append(name)
            ds.title = "GFS v17 history stream (gfs-sfcf) of a woof hex forecast"
            ds.gfs_diag_table = table["authority"]["diag_table"]
            ds.fhzero = float(settings["fhzero_hours"])
            ds.fhzero_b = float(settings["fhzero_b_hours"])
            ds.forecast_hour = float(lead_hours)
            ds.gfs_absent = "; ".join(f"{a['name']} (line {a['line']}, {a['owner']})" for a in absent)
            if active is not None and active.pending() is not None:
                active.settle()
        finally:
            ds.close()
        if active is not None and active.pending() is not None:
            raise RuntimeError(f"history encoder: {active.pending()}'s last chunks were never written")
        os.replace(tmp, path)
    if timings is not None:
        timings["file_seconds"] = round(time.perf_counter() - file_started, 4)
    return {"schema": SCHEMA, "file": str(path), "present": present, "absent": absent,
            "lines_total": len(table["rows"]), "names_total": len(rows)}


def _row_attributes(v: Any, row: Mapping[str, Any], found: Mapping[str, str]) -> None:
    """A row's attributes, set before its data as write_snapshot_netcdf sets them (the encoder's straight chunk
    writes and the flush that follows them leave the variable's definition finished)."""
    v.units = row["units"]
    v.long_name = row["long_name"]
    v.gfs_time_operation = row["op"] + ("" if row["reset"] == "none" else f" ({row['reset']})")
    v.gfs_diag_table_line = int(row["line"])
    v.gfs_level = row["level"]
    v.source = found.get(row["name"], "frame state")


def prefetch_rows(session: Any, rows: list, values: dict, ncell: int) -> None:
    """Start every row's chunks in the open encoder session, in the order the writer writes them.

    Each value is replaced by the float32 C-ordered array that was prefetched, so the writer hands the session
    that same buffer, and a field on cells is prefetched as the (1, nCells) payload the writer passes
    (``Session.write`` reads it as transposed).  THE BREAKAGE THIS PREVENTS (4 Dec 2026, a 24-core host, a 60 km gfs_v17
    run with GPUWM_FWD_SPEED=1): every field on cells was prefetched with transposed=False and every float64 field
    from a copy, so the writer found each prefetched job unlike its payload, dropped it and pushed it again behind
    every other prefetched job.  Once more fields were prefetched than the encoder's window (3 per worker: 4 to
    72 on a 24-core node), the workers held built chunks nobody would take and the writer waited on a chunk no
    worker would build: the f000 gfs-sfcf file never closed and the forecast stopped at its first hour."""
    for row in rows:
        name = row["name"]
        data = values.get(name)
        if data is None:
            continue
        array = np.ascontiguousarray(data, dtype=np.float32)
        if array.ndim == 1 and array.size == ncell:
            values[name] = array
            session.prefetch(name, array, ("Time", "nCells"), transposed=True)
        elif array.ndim == 2:
            values[name] = array
            session.prefetch(name, array, ("Time", "nCells", "nVertLevels"), transposed=True)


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
    codec = history_compression.history_codec()
    if fast_io and ncell > 0:
        # The file's Time is unlimited (write_frame), and netCDF-C chunks an unlimited Time's fields differently
        # from a fixed Time of 1: THE BREAKAGE THIS PREVENTS (30 km, 655,362 cells): the probe's [1, 218454, 19]
        # against the file's [1, 218454, 14] dropped every 3-D prefetched field and the frame never closed.
        lengths = {"Time": None, "nCells": ncell}
        dims_list = [("Time", "nCells")]
        if nlev is not None and nlev > 0:
            lengths["nVertLevels"] = int(nlev)
            dims_list.append(("Time", "nCells", "nVertLevels"))
        layouts = history_deflate._layout(lengths, dims_list)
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

    def write_now(self, job: dict[str, Any]) -> None:
        """Submit one frame and return once its file is written (or its write failed and was recorded): for a
        caller whose frame arrays are released when it returns (the several-rank history build)."""
        done = threading.Event()
        self.submit({**job, "_done": done})
        done.wait()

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
            done = job.pop("_done", None)
            try:
                self._write(job)
            except Exception as error:  # noqa: BLE001 - an optional stream never stops the forecast
                self.stream.fail("write", error)
            finally:
                with self._cv:
                    self._pending -= 1
                    self._cv.notify_all()
                if done is not None:
                    done.set()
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


# ------------------------------------------------------------------------------------------------------------
# several ranks: each rank folds its own owned cells; the coordinator gathers the rows and writes one file
#
# THE BREAKAGE THIS PREVENTS (gfs_v17 on two cards at 30 km, 1 Dec 2026; docs/gfs-v17.md): a run on several ranks
# wrote every model history frame and no gfs-sfcf file.  Every row is a function of its own column (a per-cell fold
# of that cell's step fields, or a per-column formula of the frame), so each rank folds its owned cells exactly as
# one card folds them, and the coordinator's file holds the one-card file's values.

def attach_rank(stack: dict[str, Any], cp: Any, *, mesh: Any, n_owned: int, suite_enabled: bool | None,
                initial: bool, t_seconds: float, dt_seconds: float,
                restart: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """Arm the stream on one rank (its owned cells, which lead its local ordering), or leave it off.

    ``initial``: seed now (a run from its start).  ``restart``: on a resume, this rank's checkpoint entry; its
    ``CHECKPOINT_KEY`` record (written by :func:`rank_checkpoint`) continues the buckets, as one card does.

    THE BREAKAGE THIS PREVENTS (gfs_v17 on several ranks, resumed, 4 Dec 2026): the rank checkpoints did not carry
    the stream, so a resumed run on several ranks started its running averages, extremes and bucket amounts again at
    the resume and its gfs-sfcf files after the resume differed from the one-card files of the same run."""
    stream = for_arwen(cp, n_cells=int(n_owned), suite_enabled=suite_enabled)
    stack["gfs_history"] = stream
    if stream is None:
        return None
    try:
        geometry = arwen_geometry(mesh, stack["driver"], cp)
        n = int(n_owned)
        stack["gfs_geometry"] = {"latCell": np.ascontiguousarray(geometry["lat"][:n]),
                                 "lonCell": np.ascontiguousarray(geometry["lon"][:n]),
                                 "zgrid": (None if geometry["zgrid"] is None
                                           else np.ascontiguousarray(geometry["zgrid"][..., :n]))}
    except Exception as error:  # noqa: BLE001 -- an optional stream never stops the forecast
        stream.fail("rank geometry", error)
        return {"armed": False, "error": stream.error}
    update_from_backend(stream, stack["backend"], t_seconds=t_seconds, dt_seconds=dt_seconds, seed=True)
    if not initial:
        # After the seed, as on one card: the checkpointed buckets replace the seed's (a checkpoint written before
        # the ranks carried the stream keeps the seed, and restore_stream says so).
        restore_stream(stream, None if restart is None else restart.get(CHECKPOINT_KEY))
    return {"armed": stream.error is None, "n_owned": n, "error": stream.error}


def rank_checkpoint(stack: Mapping[str, Any]) -> dict[str, Any] | None:
    """This rank's stream state for its checkpoint entry (None: the stream is off or has stopped).

    Taken after the frame's :func:`rank_take` and its resets, as the one-card checkpoint is."""
    stream = stack.get("gfs_history")
    return None if stream is None else export_stream(stream)


def rank_update(stack: Mapping[str, Any], *, t_seconds: float, dt_seconds: float) -> None:
    """Fold this rank's committed step (after its step, inside its device scope)."""
    stream = stack.get("gfs_history")
    if stream is not None:
        update_from_backend(stream, stack["backend"], t_seconds=t_seconds, dt_seconds=dt_seconds)


def rank_take(stack: Mapping[str, Any], t_seconds: float) -> dict[str, Any] | None:
    """This rank's rows at a frame (host float32, its owned cells) and the stream's state the file names.

    Called at every frame, in step order, like :func:`take_frame` on one card (it applies the frame's resets).
    A rank whose stream stopped hands None: the coordinator then writes no file for any later frame."""
    stream = stack.get("gfs_history")
    if stream is None:
        return None
    if stream.error is not None:
        return {"error": stream.error}
    try:
        pending = take_frame(stream, t_seconds)
        rows = pending.result() if hasattr(pending, "result") else pending
        return {"rows": {k: np.array(v, dtype=np.float32, copy=True) for k, v in rows.items()},
                "found": dict(stream.found), "settings": dict(stream.settings), "steps": int(stream.steps),
                "error": None}
    except Exception as error:  # noqa: BLE001
        stream.fail("rank rows", error)
        return {"error": stream.error}


class RanksStream:
    """The coordinator's view of the several-rank stream: the table and settings the writer reads, and its fault.

    Every rank folds with the same table and the same settings (the same environment), so these are the file's."""

    xp = np

    def __init__(self) -> None:
        self.table = load_table()
        self.settings = settings_from_env(self.table)
        self.error: str | None = None
        self.found: dict[str, str] = {}
        self.steps = 0

    def fail(self, where: str, error: BaseException | str) -> None:
        self.error = f"{where}: {error if isinstance(error, str) else f'{type(error).__name__}: {error}'}"
        print(f"gfs_history: stopped ({self.error}); the forecast goes on without the GFS stream",
              file=sys.stderr, flush=True)


def ranks_geometry(layouts: Any, per_rank: list[Mapping[str, Any]], assemble: Any) -> dict[str, Any]:
    """The whole mesh's geometry from each rank's owned slices (``assemble`` = assemble_owned_arrays)."""
    names = ["latCell", "lonCell"] + (["zgrid"] if per_rank[0].get("zgrid") is not None else [])
    whole = assemble(layouts, [{n: rank[n] for n in names} for rank in per_rank],
                     kinds={n: "cell" for n in names}, native_pads=())
    zgrid = whole.get("zgrid")
    return {"lat": np.asarray(whole["latCell"]).reshape(-1), "lon": np.asarray(whole["lonCell"]).reshape(-1),
            "zgrid": None if zgrid is None else np.asarray(zgrid, dtype=np.float64),
            "ter": None if zgrid is None else np.asarray(zgrid, dtype=np.float64)[0]}


def ranks_frame_job(stream: RanksStream, layouts: Any, per_rank: list[Mapping[str, Any] | None], assemble: Any,
                    output_root: Path, label: str, step: int, dt_seconds: float,
                    arrays: Mapping[str, Any]) -> dict[str, Any] | None:
    """One frame's job from every rank's rows (None, and the stream stopped, when a rank's stream failed)."""
    if stream.error is not None:
        return None
    failed = [rank for rank, item in enumerate(per_rank) if item is None or item.get("error")]
    if failed:
        stream.fail("rank rows", "; ".join(f"rank {rank}: {(per_rank[rank] or {}).get('error') or 'not armed'}"
                                           for rank in failed))
        return None
    names = sorted(set.intersection(*(set(item["rows"]) for item in per_rank)))
    rows = assemble(layouts, [{n: item["rows"][n] for n in names} for item in per_rank],
                    kinds={n: "cell" for n in names}, native_pads=()) if names else {}
    found: dict[str, str] = {}
    for item in per_rank:
        for key, value in item["found"].items():
            found.setdefault(key, value)
    stream.found, stream.steps = found, int(per_rank[0]["steps"])
    day, clock = label.split("_", 1)
    return {"path": str(Path(output_root) / f"gfs-sfcf.{label}.nc"), "step": int(step),
            "rows": {k: np.asarray(v, dtype=np.float32) for k, v in rows.items()},
            "arrays": {k: arrays[k] for k in FRAME_SOURCES if k in arrays},
            "xtime": f"{day}_{clock.replace('.', ':')}", "lead_hours": step * dt_seconds / 3600.0,
            "found": dict(found), "settings": dict(per_rank[0]["settings"]), "steps": int(per_rank[0]["steps"])}


def detached_job(job: Mapping[str, Any]) -> dict[str, Any]:
    """A frame job that owns its arrays, so the GFS writer can write it after the frame's buffers are let go.

    THE BREAKAGE THIS PREVENTS (gpuwm-hex 0.7.6 on 8 cards, the paper box, 9 Dec 2026): the several-rank history
    build handed each frame's gfs-sfcf job to the writer with ``write_now``, because the job's ``arrays`` are views of
    the frame's own buffers; rank 0 then waited for the file at every history frame: the hour-2 capture of a 60 km
    gfs_v17 run took 1.87 s against 0.07 s on 0.7.3 (which wrote no gfs-sfcf on ranks), and the hours-2-to-4
    statistic read 1.68 s a forecast hour where the step itself runs at 1.0. The rows are already the job's own
    float32 arrays; the frame sources (a few surface fields) are copied here, a few MB at 60 km."""

    return {**job, "arrays": {name: np.array(value, copy=True) for name, value in (job.get("arrays") or {}).items()},
            "rows": {name: np.array(value, dtype=np.float32, copy=True) for name, value in (job.get("rows") or {}).items()}}


def _serve() -> int:
    """The GFS writer process: one request per frame on stdin (a spooled payload), one reply on stdout."""
    from . import history_deflate, history_spool, time_ledger
    from .history_writer import lower_writer_cpu_priority
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr   # a print here must not corrupt the reply stream
    # WOOF_HEX_HISTORY_WRITER_NICE (experimental, off by default): before any encoder or row thread exists
    lower_writer_cpu_priority()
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
