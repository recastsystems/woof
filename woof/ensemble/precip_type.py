"""CUDA driver for saved-frame precipitation type and snow, sleet and rain amounts of each ensemble member.

The ensemble's winter fields beside freezing rain (ice_accretion.py): what a single run's precipitation-type and
snowfall maps show, per member, so the ensemble reduces them like any other field (mean, spread, probabilities,
paintball, postage stamps). THE BREAKAGE THIS CLOSES (23 Nov 2026): an ensemble showed freezing rain and no
snow or sleet, although every member wrote SNOWNC, GRAUPELNC and the hydrometeors (HRRR 3 Feb 2022 06Z, 2 members:
281 ensemble products, none for snow or sleet), because the FRAM kernel kept only its freezing-rain branch.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from woof.certify.kernel_manifest import record_module

#: Accumulated since the member's first frame (NaN when that frame was not the forecast start), and the type flags.
TOTALS = ("snow_liquid_total", "snow_10to1_total", "snow_kuchera_total", "snow_nbm_total",
          "ice_pellets_total", "rain_liquid_total", "snow_model_total")
FLAGS = ("ptype_snow", "ptype_ice_pellets", "ptype_freezing_rain", "ptype_rain")
#: Instantaneous at the frame: the standing snow depth (SNOWH), mm.
STATES = ("snow_depth",)
FIELDS = TOTALS + FLAGS + STATES
#: The single run's 24 h snowfalls (snowfall_*_24h), each the change of its total since the start over the 24 h before
#: the frame, made every DAY_WINDOW_EVERY_HOURS from hour 24 (the single run's long-window cadence) from the member's
#: own totals kept on the host at those hours; and the snow depth change since the start (snow_depth_change).
#: THE BREAKAGE (ens-ptype check r3, defect 6): an ensemble offered only the totals since the start, while a single run
#: of the same set offered the 24 h snowfalls and the snow depth change.
DAY_WINDOWS = {"snow_10to1_24h": "snow_10to1_total", "snow_kuchera_24h": "snow_kuchera_total",
               "snow_nbm_24h": "snow_nbm_total", "snow_model_24h": "snow_model_total"}
DAY_WINDOW_EVERY_HOURS = 6
DEPTH_CHANGE = "snow_depth_change"

#: Fields that need the member's column (T, P, PB, PH, PHB): the sleet test's warm layer and Kuchera's Tmax.
COLUMN_FIELDS = ("snow_kuchera_total", "ice_pellets_total", "ptype_snow", "ptype_ice_pellets")
COLUMN = ("T", "P", "PB", "PH", "PHB")
#: Where the NBM snow-to-liquid ratio planes are read from: the folder the NBM step (rw_nbm_slr) fills while
#: the model runs, with ``snowlr_index.json`` naming each NBM step's period and plane (raw
#: little-endian float32 on the run's grid, NaN outside NBM) for one grid (``choice.grid``, a digest of the grid's
#: shape and float32 coordinates). Nothing here fetches or regrids.
NBM_RATIO_ENV = "GPUWM_NBM_SNOW_RATIO_DIR"
NBM_INDEX = "snowlr_index.json"
#: The caller's mark while the NBM step runs (it holds the run's start, unix seconds; the caller removes it when
#: the step ends, ready or refused). A frame after the start waits for the index while it is there, so the first
#: intervals are not added up without their ratio: a total missing one interval stays missing for the whole run.
NBM_PENDING = "snowlr_pending"
#: The longest one run's collector waits for the step for one grid (it fetches every step at once, about 10 s).
NBM_WAIT_SECONDS = 180.0
#: The (folder, grid key) pairs already waited for: each grid of a nested run waits for its own index once.
_NBM_WAITED = set()
#: nvrtc options of the type kernel (see SavedFramePrecipType._kernel).
KERNEL_OPTIONS = ("--std=c++17", "--fmad=false")
CONTRACT = {
    "method": "saved-frame-right-endpoint",
    "precipitation_type": ("lowest-level microphysics fall flux (rain x5, snow x1, graupel x3) at the frame, rate "
                           ">= 0.1 mm/h; frozen share >= 0.7: ice pellets when graupel outweighs snow, T2 <= 273.15 K "
                           "and a layer above 273.15 K lies within 3 km of the ground, else snow; frozen share <= 0.3: "
                           "freezing rain when T2 <= 273.15 K or TSK < 273.15 K, else rain; between: snow and, by T2, "
                           "freezing rain (<= 273.15 K) or rain; at T2 >= 276.15 K whatever falls is rain: ice that lands "
                           "there is hail or melting graupel "
                           "(rw_wrfbatch push_precip_type, with saved_frame_ice's freezing-rain gate); temperature and "
                           "height above ground as wrf-core makes them, so a member's map is its single run's "
                           "(rw_wrfbatch ptype_series)"),
    "ptype_flags": "1 where the member's type at the valid time is that type, else 0; the ensemble mean is the chance",
    "amounts": ("each interval's precipitation (RAINNC + RAINC + RAINSH) goes by the type at the interval's end, so the four "
                "amounts add up to it. Frozen water is the interval change of SNOWNC + GRAUPELNC; none is counted where T2 "
                ">= 276.15 K at the end. Snow or ice pellets take the whole interval, rain that fell before the change "
                "included; freezing rain and rain take the liquid and leave the frozen water to ice pellets; a mix, or no "
                "type, gives the frozen water to snow and the liquid to freezing rain at T2 <= 273.15 K, else to rain"),
    "snow_liquid_total": "the liquid of the intervals' snow (amounts), mm",
    "snow_10to1_total": "10 x the liquid of the intervals' snow and ice pellets, mm of snow (the single run's snow_10to1_window)",
    "snow_kuchera_total": ("the liquid of the intervals' snow x Kuchera ratio of the interval-end column Tmax "
                           "through 500 hPa, mm of snow (the single run's snow_kuchera_window)"),
    "snow_nbm_total": ("the liquid of the intervals' snow x the NBM snow-to-liquid ratio valid at the interval end, mm of "
                       "snow; missing where NBM gives no ratio"),
    "snow_model_total": ("interval change of the land model's SNOWFALLAC (RUC) in the share of the frozen water that is snow, "
                         "mm of snow at its own density"),
    "snow_depth": "standing snow depth SNOWH at the valid time, mm",
    "day_windows": ("snow_10to1_24h, snow_kuchera_24h, snow_nbm_24h, snow_model_24h: the member's total since the start "
                    "less its total 24 h before, every 6 h from hour 24; snow_depth_change: snow_depth less the start's"),
    "ice_pellets_total": ("the intervals that end as ice pellets, and the frozen water of those that end as freezing rain or "
                          "rain, mm"),
    "rain_liquid_total": "the liquid of the intervals that end as rain (amounts), mm; freezing rain is freezing_rain_total",
    "missing": "no zero fill across missing inputs, counter resets or an unobserved start",
}


def memory_plan(shape):
    """One serialized callback workspace per device and geometry (surface planes only; the column is read in place)."""
    from woof.ensemble.batch_storage import BatchArraySpec, BatchMemoryPlan
    names = ("T2", "TSK", "PSFC", "QRAIN", "QSNOW", "QGRAUP", "SNOWNC", "GRAUPELNC", "SNOWFALLAC", "SNOWH", "HGT", "ratio",
             "zero", "previous_rain", "previous_snownc", "previous_graupelnc", "previous_snowfallac",
             *(f"previous_{n}" for n in TOTALS),
             *(f"{n}_out" for n in FIELDS))
    return BatchMemoryPlan(tuple(BatchArraySpec(f"ptype:{n}", tuple(shape), "shared") for n in names), reserved_bytes=0)


def nbm_grid_key(latitude, longitude):
    """rw_nbm_slr's grid key: SHA-256 of ny, nx (u64 little-endian) and the float32 latitudes then longitudes."""
    import hashlib
    latitude = np.ascontiguousarray(latitude, dtype="<f4")
    longitude = np.ascontiguousarray(longitude, dtype="<f4")
    ny, nx = latitude.shape
    digest = hashlib.sha256(np.uint64(ny).astype("<u8").tobytes() + np.uint64(nx).astype("<u8").tobytes()
                            + latitude.tobytes() + longitude.tobytes())
    return digest.hexdigest()[:16]


def _await_nbm_step(directory, valid, key):
    """Wait, once per grid and at most NBM_WAIT_SECONDS, for the NBM step to write the index of the grid ``key``
    (``snowlr_index-<key>.json``), when the caller has marked the step pending, ``valid`` (unix seconds) is after
    the run's start (the start frame needs no ratio) and that index is not there yet.

    THE BREAKAGE THIS PREVENTS (nested runs; found on a recorded run, 14 Dec 2026, an HRRR 17Z wofs ensemble with
    d01 3 km 172 x 142 and d02 1 km 456 x 366): a nested run's domains share the folder, and each grid's index is
    written when the box's step has that grid's first frame, which for a nest lands after its parent's (on that run the
    nest's first outputs came 21 to 32 s after the parent's). The wait was once per folder and only for the mark, so the
    parent, its own index written, waited on the nest's step, and the nest, asked after the parent had waited, did not
    wait: it read the folder's index (the parent's), found another grid and added up its first interval without a ratio,
    which leaves its NBM-ratio snowfall missing for the whole run. Now each grid waits once, for its own index, while
    the mark is there, as rw_soundings does (rw-soundings nbm.rs ``index``)."""
    import time
    own = directory / f"snowlr_index-{key}.json"
    waited = (str(directory), key)
    if waited in _NBM_WAITED or own.is_file():
        return
    pending = directory / NBM_PENDING
    try:
        start = int(pending.read_text().strip())
    except (OSError, ValueError):
        return
    if valid <= start:
        return
    deadline = time.monotonic() + NBM_WAIT_SECONDS
    # Until this grid's index is written (rw_nbm_slr writes it whole, by rename) or the step has ended (the caller
    # removes the mark after the last rw_nbm_slr exits, ready or refused).
    while time.monotonic() < deadline and pending.is_file() and not own.is_file():
        time.sleep(0.2)
    _NBM_WAITED.add(waited)


def nbm_ratio_plane(latitude, longitude, valid_time, directory=None):
    """The NBM ratio plane for the interval that ends at ``valid_time`` on this grid, or None when the NBM step wrote
    none for it (no folder, another grid, a time NBM does not reach): the snowfall is then not offered."""
    import calendar
    import json
    directory = directory or os.environ.get(NBM_RATIO_ENV)
    if not directory:
        return None
    if hasattr(valid_time, "utctimetuple"):
        valid = calendar.timegm(valid_time.utctimetuple())
    else:
        from datetime import datetime, timezone
        valid = int(datetime.strptime(str(valid_time), "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
    key = nbm_grid_key(latitude, longitude)
    _await_nbm_step(Path(directory), valid, key)
    # This grid's own index first (a nested run's domains share the folder: rw_nbm_slr writes
    # snowlr_index-<grid>.json for each), else the folder's.
    index = None
    for name in (f"snowlr_index-{key}.json", NBM_INDEX):
        try:
            index = json.loads((Path(directory) / name).read_text(encoding="utf-8"))
            break
        except (OSError, ValueError):
            continue
    if index is None:
        return None
    shape = np.shape(latitude)
    if (index.get("ny"), index.get("nx")) != tuple(shape) or (index.get("choice") or {}).get("grid") != key:
        return None
    for step in index.get("steps", []):
        if step["period_start_unix"] < valid <= step["period_end_unix"]:
            plane = np.fromfile(Path(directory) / step["file"], dtype="<f4")
            if plane.size != int(np.prod(shape)):
                raise ValueError(f"{step['file']} holds {plane.size} values; the grid has {int(np.prod(shape))}")
            return plane.reshape(shape)
    return None


class SavedFramePrecipType:
    """Only CUDA launch and storage here; the weather arithmetic lives in core/kernels/precip_type.cu."""

    def __init__(self, array_module):
        self.xp = array_module
        self.history = {}
        self.kernels = {}
        self.workspaces = {}
        self.nbm_frames = 0
        self.column_note = None

    def invalidate(self, key):
        prior = self.history.get(key)
        if prior is not None:
            for name in TOTALS:
                prior[name].fill(np.nan)

    def _kernel(self, device):
        if device not in self.kernels:
            source = (Path(__file__).parents[1] / "core/kernels/precip_type.cu").read_text()
            # --fmad=false: no multiply-add is fused, so each total is rounded as the Rust single-run path rounds it
            # (rw_wrfbatch ptype_series; ens-ptype check r2, defect 2).
            module = self.xp.RawModule(code=source, options=KERNEL_OPTIONS)
            self.kernels[device] = module.get_function("saved_frame_precip_type")
            record_module("woof.ensemble.precip_type:saved-frame", source=source,
                          options=KERNEL_OPTIONS, module=module)
        return self.kernels[device]

    def submit(self, key, tick, fields, rain, *, ratio=None):
        """This member frame's type flags and running totals, ``{field: device plane}``; {} when it cannot say.

        ``rain`` is the member's cumulative precipitation (RAINNC + RAINC + RAINSH) on the device; ``ratio`` an
        optional NBM snow-to-liquid plane for this valid time (NaN outside NBM).
        """
        xp = self.xp
        required = ("T2", "PSFC", "QRAIN", "QSNOW", "SNOWNC")
        if not all(name in fields for name in required):
            # No diagnostic, so the manifest names the fields unavailable instead of drawing false zeros.
            self.invalidate(key)
            return {}
        shape = rain.shape
        device = int(xp.cuda.runtime.getDevice())
        workspace_key = (device, tuple(shape))
        if workspace_key not in self.workspaces:
            from woof.ensemble.batch_storage import BatchStorage
            self.workspaces[workspace_key] = BatchStorage(memory_plan(shape), 1, array_module=xp,
                available_bytes=int(xp.cuda.runtime.memGetInfo()[0]))
        buffers = self.workspaces[workspace_key].arrays
        get = lambda name: buffers[f"ptype:{name}"]

        def surface(name, target=None):
            value = fields[name]
            if value.ndim == 3:
                value = value[0]
            if value.shape != shape:
                raise ValueError(f"saved-frame precipitation type {name} grid differs from precipitation")
            target = get(target or name)
            if isinstance(value, np.ndarray):
                target.set(np.ascontiguousarray(value, dtype=np.float32))
            else:
                xp.copyto(target, value)
            return target

        zero = get("zero")
        zero.fill(0)
        inputs = {name: surface(name) for name in required}
        skin = surface("TSK") if "TSK" in fields else inputs["T2"]
        have_graupel = "QGRAUP" in fields and "GRAUPELNC" in fields
        graupel = surface("QGRAUP") if have_graupel else zero
        graupelnc = surface("GRAUPELNC") if have_graupel else zero
        have_model_snow = "SNOWFALLAC" in fields
        snowfallac = surface("SNOWFALLAC") if have_model_snow else zero
        have_depth = "SNOWH" in fields
        snowh = surface("SNOWH") if have_depth else zero
        # The terrain the single run's height above ground is taken from (wrf-core height_agl = height - HGT).
        have_hgt = "HGT" in fields
        hgt = surface("HGT") if have_hgt else zero
        column, levels, by_level = self._column(fields, shape)
        if ratio is not None:
            if tuple(ratio.shape) != tuple(shape):
                raise ValueError("NBM snow ratio grid differs from precipitation")
            target = get("ratio")
            target.set(np.ascontiguousarray(ratio, dtype=np.float32)) if isinstance(ratio, np.ndarray) \
                else xp.copyto(target, ratio)
            ratio_plane = target
        else:
            ratio_plane = zero
        prior = self.history.get(key)
        if prior is not None and tick <= prior["tick"]:
            raise ValueError("saved-frame precipitation type clock must advance; duplicate output would double totals")
        previous = {name: get(f"previous_{name}") for name in ("rain", "snownc", "graupelnc", "snowfallac", *TOTALS)}
        if prior is None:
            # The first frame starts every interval from itself. A member first seen after the start cannot
            # recover what fell before it: its totals stay missing, never zero.
            xp.copyto(previous["rain"], rain)
            xp.copyto(previous["snownc"], inputs["SNOWNC"])
            xp.copyto(previous["graupelnc"], graupelnc)
            xp.copyto(previous["snowfallac"], snowfallac)
            for name in TOTALS:
                previous[name].fill(0 if tick == 0 else np.nan)
            hours = 0.0
        else:
            hours = (tick - prior["tick"]) / 3_600_000_000
            for name in ("rain", "snownc", "graupelnc", "snowfallac", *TOTALS):
                previous[name].set(prior[name])
        outputs = {name: get(f"{name}_out") for name in FIELDS}
        count = int(rain.size)
        theta, pressure, base_pressure, geopotential, base_geopotential = column or (zero,) * 5
        self._kernel(device)(
            ((count + 255) // 256,), (256,),
            (rain, previous["rain"], inputs["SNOWNC"], previous["snownc"], graupelnc, previous["graupelnc"],
             inputs["T2"], skin, inputs["PSFC"], inputs["QRAIN"], inputs["QSNOW"], graupel,
             theta, pressure, base_pressure, geopotential, base_geopotential, ratio_plane,
             snowfallac, previous["snowfallac"], snowh, hgt,
             *(previous[name] for name in TOTALS[:6]), previous["snow_model_total"],
             *(outputs[name] for name in TOTALS[:6]), outputs["snow_model_total"], outputs["snow_depth"],
             *(outputs[name] for name in FLAGS),
             np.uint64(count), np.int32(levels), np.int32("TSK" in fields), np.int32(have_graupel),
             np.int32(column is not None), np.int32(ratio is not None), np.float64(hours),
             np.int32(by_level[0]), np.int32(by_level[1]), np.int32(have_model_snow), np.int32(have_depth),
             np.int32(have_hgt)))
        self.history[key] = {"tick": tick, "rain": xp.asnumpy(rain), "snownc": xp.asnumpy(inputs["SNOWNC"]),
                             "graupelnc": xp.asnumpy(graupelnc), "snowfallac": xp.asnumpy(snowfallac),
                             **{name: xp.asnumpy(outputs[name]) for name in TOTALS}}
        if ratio is not None:
            self.nbm_frames += 1
        result = dict(outputs)
        if column is None:
            # The sleet test and Kuchera need the column; without it they are not offered, not drawn empty, and the
            # run says why once.
            for name in COLUMN_FIELDS:
                result.pop(name)
            if self.column_note is None:
                missing = [name for name in COLUMN if name not in fields]
                self.column_note = (f"ensemble precipitation type: no member column ({', '.join(missing) or 'shapes differ'}); "
                                    "snow, sleet and Kuchera are not offered")
                import sys
                print(self.column_note, file=sys.stderr, flush=True)
        if ratio is None:
            result.pop("snow_nbm_total")
        if not have_model_snow:
            result.pop("snow_model_total")   # a land model without SNOWFALLAC (Noah): not offered, as the single run
        if not have_depth:
            result.pop("snow_depth")
        self._day_windows(key, tick, result)
        return result

    def _day_windows(self, key, tick, result):
        """Add DAY_WINDOWS and DEPTH_CHANGE to ``result`` (in place) where the member's own totals allow."""
        xp = self.xp
        kept = getattr(self, "day_snapshots", None)
        if kept is None:
            kept = self.day_snapshots = {}
        lead = tick / 3_600_000_000
        whole = abs(lead - round(lead)) < 1e-6 and round(lead) % DAY_WINDOW_EVERY_HOURS == 0
        mine = kept.setdefault(key, {})
        if "snow_depth" in result:
            if tick == 0:
                mine["start_depth"] = xp.asnumpy(result["snow_depth"])
            if "start_depth" in mine:
                result[DEPTH_CHANGE] = result["snow_depth"] - xp.asarray(mine["start_depth"])
        if not whole:
            return
        hour = int(round(lead))
        then = mine.get(hour - 24)
        if then is not None:
            for window, total in DAY_WINDOWS.items():
                if total in result and total in then:
                    result[window] = result[total] - xp.asarray(then[total])
        mine[hour] = {total: xp.asnumpy(result[total]) for total in DAY_WINDOWS.values() if total in result}
        for old in [h for h in mine if isinstance(h, int) and h <= hour - 24]:
            del mine[old]

    def _column(self, fields, shape):
        """(theta perturbation, P, PB, PH, PHB) as contiguous float32 device arrays read in place, the mass levels, and
        whether PB and PHB are one value per level (a flat base state, as a resident member's state holds them)."""
        none = (None, 0, (0, 0))
        if not all(name in fields for name in COLUMN):
            return none
        xp = self.xp
        arrays, by_level = [], []
        for name in COLUMN:
            value = fields[name]
            if name in ("PB", "PHB") and getattr(value, "ndim", 0) == 3 and any(s == 0 for s in value.strides[1:]):
                value = value[:, 0, 0]        # a broadcast level profile: read its levels, never a copied volume
            value = xp.asarray(value, dtype=np.float32)
            flat = name in ("PB", "PHB") and value.ndim == 1
            if not flat and (value.ndim != 3 or tuple(value.shape[1:]) != tuple(shape)):
                return none
            arrays.append(xp.ascontiguousarray(value))
            if name in ("PB", "PHB"):
                by_level.append(int(flat))
        levels = arrays[0].shape[0]
        if any(a.shape[0] != levels for a in arrays[1:3]) or any(a.shape[0] != levels + 1 for a in arrays[3:]):
            return none
        return tuple(arrays), levels, tuple(by_level)
