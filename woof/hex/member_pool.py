"""A roster member's hours in woof's own member pool, written while the member steps (experimental, opt-in).

A member roster (``gpuwm.roster.v1``) may span both engines.  woof's regional members keep their fields per hour as a
``gpuwm.member-pool.v1`` folder on the roster's lattice, and ``woof ensemble-products --members`` draws one set of
ensemble maps from any list of such folders.  This module writes the SAME folder for a hex member, on either hex mesh (a
region or a zoom globe):

  lattice   the regional members' own grid (:class:`Lattice`): the grid of the experiment ``woof domain`` wrote
            (``--lattice EXPERIMENT.toml``), computed by woof's own projection code, or, with no experiment named, the
            same rule over the roster's ``regional.domain`` and ``dxKm``.  The converter lands a history frame on it
            point for point (its ``lambert:`` window), and the coordinates are the same bytes as woof's, which the
            collector requires of every member.
  fields    woof's own member diagnostics (:class:`woof.ensemble.batch_product_output.HeadlineDiagnosticCollector`,
            one member, no map asked): the same kernels, names, units and rain windows a regional member's pool holds.
            Outside the 3 km core every field is NaN, which the collector masks.
  columns   the same converted frame's column store (``members/<id>/columns/d01/<stamp>Z.wcol``), so a sounding can be
            asked of every member.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.7 to 0.7.15): a roster's hex members wrote ``gpuwm-hex.roster-pool/v1``, WRF
field names on the converter's own window grid, with no index and no coordinates.  woof's collector reads only
``gpuwm.member-pool.v1`` and refuses members on different lattices, so hex and regional members could not be drawn
together, and not one hex pool could be read.  It was also written only after a member's last hour.

It runs as one process beside the forecasts (:class:`PoolBeside`; ``python -m woof.hex.member_pool PLAN.json``): it
follows each member's forecast folder, takes every frame the forecast has closed, and writes that hour at once.  The
converter and the column writer run on the CPU; the diagnostics run on the card the door names, for a moment an hour.  A
member whose pool fails is named in the receipt and the others go on.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime as _dt
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import MpasPortError

#: woof's schemas (woof/ensemble/pool.py, woof/ensemble/roster.py).
POOL_SCHEMA = "gpuwm.member-pool.v1"
RECORD_SCHEMA = "gpuwm.roster-member.v1"
PLAN_SCHEMA = "gpuwm-hex.member-pool-plan/v1"
RECEIPT_SCHEMA = "gpuwm-hex.member-pool-receipt/v1"
ENGINE = "hex"
TIME_FORMAT = "%Y-%m-%d_%H:%M:%S"
#: How often the writer looks for a closed frame, seconds.
POLL_SECONDS = 0.5
#: Tries of one member hour before that member's pool is given up (a converter killed by a full host succeeds again).
TRIES = 2
#: The word a ran, lost or refused member's record carries: the regional engine's own (woof.ensemble.roster_door).
OUTCOMES = {"ran": "succeeded", "missing": "failed", "refused": "refused"}


class MemberPoolError(MpasPortError):
    """A member pool that cannot be written, and the message names what would break."""


# ---------------------------------------------------------------------------------------------------------------------
# the lattice
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Lattice:
    """The grid every member's pool is on: the converter window that lands on it, and woof's own coordinates."""

    window: str
    latitude: np.ndarray
    longitude: np.ndarray
    source: str

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.latitude.shape)


def lattice_from_grid(grid: Any, source: str) -> Lattice:
    """A woof domain grid (:class:`woof.static.projection.ProjectedGrid`) as the pool's lattice."""
    words = grid.definition()
    latitude, longitude = grid.latlon_mass()
    ny, nx = latitude.shape
    if words["map_proj"] != "lambert":
        raise MemberPoolError(f"{source}: its grid is {words['map_proj']}; a hex member lands on a Lambert grid only "
                              "(write the experiment with `woof domain --projection lambert`)")
    if abs(words["known_x"] - (nx + 1) / 2.0) > 1e-6 or abs(words["known_y"] - (ny + 1) / 2.0) > 1e-6:
        raise MemberPoolError(f"{source}: its first domain is not centred on its reference point, and the converter's "
                              "Lambert window is; name an experiment whose first domain is")
    window = (f"lambert:{float(words['ref_lat'])!r},{float(words['ref_lon'])!r},{float(words['dx'])!r},{nx},{ny},"
              f"{float(words['truelat1'])!r},{float(words['truelat2'])!r},{float(words['stand_lon'])!r}")
    return Lattice(window, np.ascontiguousarray(latitude, dtype=np.float32),
                   np.ascontiguousarray(longitude, dtype=np.float32), source)


def lattice_from_experiment(path: str | Path) -> Lattice:
    """The first domain's grid of an experiment ``woof domain`` wrote: the grid the regional members run on."""
    from woof.experiment import load_experiment
    from woof.static.projection import grids_from_projection_config

    path = Path(path)
    try:
        grids = grids_from_projection_config(load_experiment(path))
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise MemberPoolError(f"--lattice {path}: {error}") from None
    if not grids:
        raise MemberPoolError(f"--lattice {path}: the experiment names no domain")
    return lattice_from_grid(grids[0], f"--lattice {path}")


def lattice_from_roster(doc: Mapping[str, Any]) -> Lattice | None:
    """The roster's own box (``regional.domain``, ``regional.dxKm``) as a Lambert grid, by ``woof domain``'s rule for
    a point's cone (true latitudes 10 degrees either side, within 15 to 70); None when the roster names no box.

    Right for a set whose members are all hex.  Beside regional members the experiment's own grid is the one to name
    (``--lattice``): ``woof domain`` sizes a drawn area its own way, and one cell of difference is another lattice."""
    from woof.static.projection import projection_class

    regional = doc.get("regional") or {}
    domain = regional.get("domain") or {}
    try:
        lat, lon = float(domain["lat"]), float(domain["lon"])
        width, height = float(domain["widthKm"]), float(domain["heightKm"])
    except (KeyError, TypeError, ValueError):
        return None
    dx = float(regional.get("dxKm") or 3.0)
    sign = -1.0 if lat < 0.0 else 1.0
    nx, ny = max(2, int(round(width / dx))), max(2, int(round(height / dx)))
    grid = projection_class("lambert")(lat, lon, sign * round(max(15.0, abs(lat) - 10.0), 2),
                                       sign * round(min(70.0, abs(lat) + 10.0), 2), lon, dx * 1000.0, dx * 1000.0,
                                       nx + 1, ny + 1)
    return lattice_from_grid(grid, "the roster's regional.domain")


def lattice_for(doc: Mapping[str, Any], experiment: str | Path | None = None, *, needed: bool = True) -> Lattice | None:
    """The pool's lattice, read before any download or mesh: ``--lattice EXPERIMENT.toml``'s grid, else the roster's own
    box, else None (no pool; refused when the pool is the run's only product, ``needed``: ``--no-products``)."""
    lattice = lattice_from_experiment(experiment) if experiment is not None else lattice_from_roster(doc)
    if lattice is None and needed:
        raise MemberPoolError("the roster names no regional.domain (lat, lon, widthKm, heightKm), the box its "
                              "members' hours are pooled on, and --no-products draws nothing else")
    return lattice


def core_mask(latitude, longitude, centre: Sequence[float], radius_km: float) -> np.ndarray:
    """True where a lattice point lies inside the 3 km core (great-circle distance from its centre)."""
    lat0, lon0 = (math.radians(float(v)) for v in centre)
    lat = np.radians(np.asarray(latitude, dtype=np.float64))
    lon = np.radians(np.asarray(longitude, dtype=np.float64))
    cosine = np.sin(lat0) * np.sin(lat) + np.cos(lat0) * np.cos(lat) * np.cos(lon - lon0)
    distance = 6371.229 * np.arccos(np.clip(cosine, -1.0, 1.0))
    return distance <= float(radius_km)


# ---------------------------------------------------------------------------------------------------------------------
# the member's record
# ---------------------------------------------------------------------------------------------------------------------
def member_record(doc: Mapping[str, Any], member: Mapping[str, Any], *, folder: Path | None = None) -> dict[str, Any]:
    """``members/<id>/roster-member.json`` in the form woof files a regional member's
    (:func:`woof.ensemble.roster_door.file_members`): the pooled collector reads its ``row``, ``label``, ``engine``,
    ``cycle`` and ``run_start``, a pooled run's reader its ``outcome``.  This engine's own words follow.

    ``outcome`` is absent while the member runs.  THE BREAKAGE THIS PREVENTS: the hex record said ``ran``, a word the
    pooled run's reader takes for a failure, so a member that had finished would have been run again."""
    row = dict(member.get("roster_row") or {})
    outcome = "refused" if member.get("refused") else OUTCOMES.get(str(member.get("outcome") or ""))
    pool = dict(member.get("pool") or {})
    held = folder is not None and (folder / "pool" / "pool.json").is_file()
    if outcome == "succeeded" and pool.get("error"):
        outcome = "no pool"
    pool.pop("folder", None)
    return {"schema": RECORD_SCHEMA, "row": row.get("id") or member.get("key"), "label": row.get("label"),
            "engine": ENGINE, "roster": doc.get("roster"), "cycle": doc.get("cycle"),
            # Its totals count from its first pooled hour, the roster's cycle, whenever its own run began.
            "run_start": doc.get("cycle"), "member_index": member.get("member_index"),
            "start": member.get("start_words"), "stochastic": member.get("roster_stochastic"),
            "physics": member.get("physics_suite") or (doc.get("hex") or {}).get("physics"), "hours": member.get("hours"),
            "keepForLag": bool(member.get("keep_for_lag")), "perturbation": member.get("perturbation"),
            "perturbation_receipt": member.get("perturbation_receipt"),
            "pool": {"path": "pool", **pool} if held or pool else None,
            **({"outcome": outcome} if outcome else {}),
            **({"refusal": member["refused"]} if member.get("refused") else {}),
            "roster_row": row or None, "source": member.get("row"), "source_cycle": member.get("source_cycle"),
            "lead_hours": member.get("lead_hours"), "outside": member.get("outside"),
            "start_time": member.get("start_time"), "valid_time": member.get("valid_time"),
            "history_from_minutes": member.get("history_from_minutes"), "init": member.get("init"),
            "input": member.get("input"), "forecast": member.get("forecast"),
            "hour_48_written": member.get("hour_48_written")}


def write_record(doc: Mapping[str, Any], member: Mapping[str, Any], folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "roster-member.json"
    _write_json(path, member_record(doc, member, folder=folder))
    return path


def _write_json(path: Path, document: Any) -> None:
    pending = path.with_name(path.name + ".tmp")
    pending.write_text(json.dumps(document, indent=1, default=str) + "\n", encoding="utf-8")
    pending.replace(path)


# ---------------------------------------------------------------------------------------------------------------------
# the writer (its own process)
# ---------------------------------------------------------------------------------------------------------------------
class _Frame:
    """A converted frame's fields as woof's collector reads a streamed member's."""

    def __init__(self, fields: Mapping[str, Any]):
        self._fields = dict(fields)

    def history_fields(self):
        return self._fields


def _say(text: str) -> None:
    print(f"{_dt.datetime.now(_dt.timezone.utc):%H:%M:%SZ} {text}", flush=True)


def _utc(path: Path | None = None) -> str:
    when = time.time() if path is None else Path(path).stat().st_mtime
    return _dt.datetime.fromtimestamp(when, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cores() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


class MemberHours:
    """One member's pooled hours: its frames in valid-time order, through a collector of its own."""

    def __init__(self, plan: Mapping[str, Any], member: Mapping[str, Any], lattice: Lattice, inside: np.ndarray,
                 collector_class, array_module):
        self.plan, self.member, self.lattice, self.inside = plan, dict(member), lattice, inside
        self.collector_class, self.xp = collector_class, array_module
        self.id, self.index = str(member["id"]), int(member["index"])
        self.run = Path(plan["run"])
        self.folder = self.run / "members" / self.id
        self.pool = self.folder / "pool"
        self.spool = self.run / "pool-spool" / self.id
        self.issued = _dt.datetime.strptime(str(plan["cycle"]), "%Y-%m-%dT%H")
        self.forecast: Path | None = None
        self.taken: set[str] = set()
        self.hours: list[dict[str, Any]] = []
        self.error: str | None = None
        self.collector = None
        self.column_errors: list[str] = []

    # -- which frames ---------------------------------------------------------------------------------------------
    def source(self) -> Path | None:
        """The member's forecast folder: the newest try that has closed a frame."""
        from .first_look import closed_frames

        found = [(max(path.stat().st_mtime_ns for path in frames), folder)
                 for folder in (self.run / "ensemble").glob(f"*/{self.id}") if folder.is_dir()
                 for frames in [[path for path in closed_frames(folder) if path.is_file()]] if frames]
        return max(found)[1] if found else None

    def new_frames(self) -> list[tuple[str, Path]]:
        """Closed frames at or after the roster's cycle that no pool hour was made from yet, in time order."""
        from .first_look import closed_frames
        from .products_door import frame_stamp

        folder = self.source()
        if folder is None:
            return []
        if folder != self.forecast:
            # A member run again (its group was retried) is another forecast: its hours are written from its start.
            self.reset(folder)
        found = []
        for path in closed_frames(folder):
            stamp = frame_stamp(path)
            if stamp is None or stamp in self.taken:
                continue
            if _dt.datetime.strptime(stamp, TIME_FORMAT) >= self.issued:
                found.append((stamp, path))
        return sorted(found)

    def reset(self, folder: Path | None) -> None:
        self.close()
        shutil.rmtree(self.spool, ignore_errors=True)
        shutil.rmtree(self.pool, ignore_errors=True)
        self.forecast, self.taken, self.hours = folder, set(), []

    # -- one frame ------------------------------------------------------------------------------------------------
    def convert(self, stamp: str, history: Path) -> tuple[Path, float]:
        """The history on the lattice (the products door's own remap); its path and seconds.  CPU."""
        from . import render_door
        from .ensemble_products import EXPORT_FORMAT, frame_field_set

        began = time.monotonic()
        scratch = self.spool / "frames" / stamp.replace(":", "_")
        shutil.rmtree(scratch, ignore_errors=True)
        render_door.convert_frames(
            Path(self.plan["convert"]), histories=[history], mesh=Path(self.plan["grid"]), scratch=scratch,
            window=self.lattice.window, field_set=frame_field_set(Path(self.plan["convert"])),
            simulation_start=str(self.member["start_time"]), nc_format=EXPORT_FORMAT, init=Path(self.member["init"]), remap="product", jobs=1, explicit_jobs=True)
        made = sorted((scratch / "frames").glob("wrfout*"))
        if len(made) != 1:
            raise MemberPoolError(f"member {self.id}: the converter wrote {len(made)} frames for {stamp}")
        return made[0], time.monotonic() - began

    def submit(self, stamp: str, frame: Path) -> float:
        """The frame through woof's member diagnostics into the pool; seconds.  The card."""
        from .ensemble_products import GUST_FRAME_FIELDS, read_frame

        began = time.monotonic()
        fields, latitude, longitude = read_frame(frame, GUST_FRAME_FIELDS)
        if latitude.shape != self.lattice.shape or not (np.array_equal(latitude, self.lattice.latitude)
                                                        and np.array_equal(longitude, self.lattice.longitude)):
            raise MemberPoolError(f"member {self.id}: its {stamp} frame is not on the pool's lattice "
                                  f"({self.lattice.source}); the collector would refuse the set")
        off = ~self.inside
        for name, values in list(fields.items()):
            if values.ndim >= 2 and values.shape[-2:] == off.shape and np.issubdtype(values.dtype, np.floating):
                values = np.array(values, dtype=np.float32, order="C")
                values[..., off] = np.nan
                fields[name] = values
        if self.collector is None:
            self.open()
        self.collector.submit(state=None, streamed=_Frame(fields), metadata={"XLAT": latitude, "XLONG": longitude},
                              refl_field=None, valid_time=_dt.datetime.strptime(stamp, TIME_FORMAT), grid_id=1,
                              episode=0, member_id=self.index)
        if not (self.pool / "pool.json").is_file():
            raise MemberPoolError(f"member {self.id}: woof's collector wrote no pool for {stamp}")
        return time.monotonic() - began

    def open(self) -> None:
        """This member's collector; its pool folder is ``members/<id>/pool`` itself.

        woof writes ``<member_pool>/<domain>/<member>/``; that last folder is a link to ``members/<id>/pool``, so the
        pool is where a filed regional member's is from its first hour on and is never moved (a reader that holds a
        path to it keeps it)."""
        self.pool.mkdir(parents=True, exist_ok=True)
        live = self.spool / "member-pool" / "d01" / f"{self.index:03d}"
        live.parent.mkdir(parents=True, exist_ok=True)
        if not live.is_symlink():
            live.symlink_to(os.path.relpath(self.pool, live.parent), target_is_directory=True)
        # The cells off the mesh hold no rain counter, and each member's 10 m gust is made from its own frame with the
        # single-run map's formula: the two collector options a hex frame needs.
        self.collector = self.collector_class(
            self.spool / "diagnostics", members=1, renderer=Path(self.plan.get("renderer") or "rw_ensbatch"),
            start_time=self.issued, member_order=(self.index,), render_products=(), gpu_replay=True,
            member_pool=self.spool / "member-pool", array_module=self.xp, masked_rain_counters=True, gust=True)

    def columns(self, frame: Path) -> None:
        """The frame's column store; then the frame goes.  CPU."""
        from . import column_store

        try:
            if column_store.enabled():
                receipt = column_store.write([frame], self.folder / "columns", field_set="surface",
                                             say=lambda *a, **k: None)
                if receipt.get("missing") or receipt.get("skipped"):
                    self.column_errors.append(str(receipt.get("missing") or receipt.get("skipped"))[:300])
        except Exception as error:  # noqa: BLE001 - a store never stops a member's pool
            self.column_errors.append(f"{type(error).__name__}: {error}"[:300])
        finally:
            shutil.rmtree(frame.parent.parent, ignore_errors=True)

    def close(self) -> None:
        if self.collector is not None:
            with contextlib.suppress(Exception):
                self.collector.finish_run()
        self.collector = None

    def receipt(self) -> dict[str, Any]:
        return {"id": self.id, "forecast": None if self.forecast is None else str(self.forecast),
                "hours": self.hours, "error": self.error, "columns_missing": self.column_errors,
                "column_files": len(list((self.folder / "columns").glob("d01/*.wcol")))}


def run_writer(plan_path: Path, *, collector_class=None, array_module=None, sleep=time.sleep) -> dict[str, Any]:
    """Follow the plan's members until the door closes the plan, writing every hour as its frame closes."""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if plan.get("schema") != PLAN_SCHEMA:
        raise MemberPoolError(f"{plan_path} is not a {PLAN_SCHEMA}")
    run, closed = Path(plan["run"]), Path(plan["closed"])
    coordinates = np.load(plan["lattice"]["coordinates"])
    lattice = Lattice(plan["lattice"]["window"], coordinates["latitude"], coordinates["longitude"],
                      plan["lattice"]["source"])
    inside = core_mask(lattice.latitude, lattice.longitude, plan["core"]["centre"], plan["core"]["radius_km"])
    if collector_class is None:
        from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector as collector_class
    if array_module is None:
        import cupy as array_module
    members = [MemberHours(plan, row, lattice, inside, collector_class, array_module) for row in plan["members"]]
    # The converters and column writers share the cores with the forecasts' hosts: a few at once, each on its share.
    side = max(1, min(len(members), _cores() // 4))
    threads = max(1, min(8, _cores() // side))
    os.environ["RAYON_NUM_THREADS"] = str(threads)
    tries: dict[tuple[str, str], int] = {}

    def save(outcome: str) -> dict[str, Any]:
        document = {"schema": RECEIPT_SCHEMA, "outcome": outcome,
                    "lattice": {"window": lattice.window, "source": lattice.source, "shape": list(lattice.shape)},
                    "core": {**plan["core"], "points_inside": int(inside.sum()), "points": int(inside.size)},
                    "at_once": side, "threads": threads, "members": [member.receipt() for member in members]}
        _write_json(run / "member-pool.json", document)
        return document

    _say(f"member pool: {len(members)} members on {lattice.shape[1]} x {lattice.shape[0]} ({lattice.source}), "
         f"{int(inside.sum())} points inside the core; {side} at once, {threads} threads each")
    stores: list[concurrent.futures.Future] = []
    with (concurrent.futures.ThreadPoolExecutor(max_workers=side, thread_name_prefix="convert") as converters,
          concurrent.futures.ThreadPoolExecutor(max_workers=side, thread_name_prefix="columns") as writers):
        while True:
            ending = closed.is_file()      # read before the folders, so every frame of a closed run is seen
            lost = set(json.loads(closed.read_text(encoding="utf-8")).get("lost") or ()) if ending else set()
            jobs = []
            for member in members:
                if member.error or member.id in lost:
                    continue
                for stamp, history in member.new_frames():
                    member.taken.add(stamp)
                    jobs.append((stamp, member.index, member, history, converters.submit(member.convert, stamp,
                                                                                         history)))
            # The card takes a member's hours in time order: its rain windows need the earlier ones.
            again = set()
            for stamp, _, member, history, future in sorted(jobs, key=lambda job: job[:2]):
                try:
                    frame, convert_seconds = future.result()
                    if member.error or member.id in again:
                        continue
                    submit_seconds = member.submit(stamp, frame)
                except Exception as error:  # noqa: BLE001 - one member's pool never stops the others'
                    if member.error or member.id in again:
                        continue
                    words = f"{type(error).__name__}: {error}"[:600]
                    _say(f"{member.id} {stamp}: {words}")
                    tries[(member.id, stamp)] = tries.get((member.id, stamp), 0) + 1
                    if tries[(member.id, stamp)] < TRIES:
                        again.add(member.id)
                    else:
                        member.error = f"{stamp}: {words}"
                    continue
                member.hours.append({"valid_time": stamp, "closed_utc": _utc(history), "written_utc": _utc(),
                                     "convert_s": round(convert_seconds, 2), "diagnose_s": round(submit_seconds, 2)})
                _say(f"{member.id} {stamp} pooled (convert {convert_seconds:.1f} s, diagnose {submit_seconds:.1f} s)")
                stores.append(writers.submit(member.columns, frame))
            for member in members:
                if member.id in again:
                    # Its hours again from the first: the rain windows are one series.
                    for store in stores:
                        store.result()
                    member.reset(member.forecast)
            if jobs:
                save("running")
                with contextlib.suppress(AttributeError):
                    array_module.get_default_memory_pool().free_all_blocks()
                continue
            if ending:
                break
            sleep(POLL_SECONDS)
        for store in stores:
            store.result()
    for member in members:
        member.close()
    shutil.rmtree(run / "pool-spool", ignore_errors=True)
    document = save("done")
    _say("member pool: " + ", ".join(f"{row['id']} {len(row['hours'])} h" + (f" ({row['error']})" if row["error"]
                                                                              else "")
                                     for row in document["members"]))
    return document


# ---------------------------------------------------------------------------------------------------------------------
# the door's side
# ---------------------------------------------------------------------------------------------------------------------
class PoolBeside:
    """The writer's process beside a run's forecasts: started once the mesh exists, closed when the forecasts end."""

    def __init__(self, run: Path, doc: Mapping[str, Any], members: Sequence[Mapping[str, Any]], *, grid: Path,
                 lattice: Lattice, env: Mapping[str, str] | None = None, card: str | None = None,
                 popen=subprocess.Popen):
        self.run, self.doc = Path(run).absolute(), doc
        self.members = [dict(member) for member in members]
        self.grid, self.lattice, self.popen = Path(grid), lattice, popen
        self.env = {**os.environ, **(env or {})}
        if card is not None:
            self.env["CUDA_VISIBLE_DEVICES"] = card
        self.plan_path = self.run / "member-pool-plan.json"
        self.closed_path = self.run / "member-pool-closed.json"
        self.log = self.run / "logs" / "member-pool.log"
        self.process = None

    def plan(self) -> dict[str, Any]:
        from .render_door import resolve_convert_exe

        coordinates = self.run / "member-pool-lattice.npz"
        np.savez(coordinates, latitude=self.lattice.latitude, longitude=self.lattice.longitude)
        return {"schema": PLAN_SCHEMA, "run": str(self.run), "roster": self.doc.get("roster"),
                "cycle": self.doc["cycle"], "grid": str(self.grid), "convert": str(resolve_convert_exe(None)),
                "renderer": _renderer(), "closed": str(self.closed_path),
                "lattice": {"window": self.lattice.window, "source": self.lattice.source,
                            "coordinates": str(coordinates)},
                "core": {"centre": [float(self.doc["place"]["lat"]), float(self.doc["place"]["lon"])],
                         "radius_km": float(self.doc["hex"]["coreRadiusKm"])},
                "members": [{"id": member["key"], "index": int(member["member_index"]), "init": str(member["init"]),
                             "start_time": str(member["start_time"])} for member in self.members]}

    def start(self) -> "PoolBeside":
        self.run.mkdir(parents=True, exist_ok=True)
        self.closed_path.unlink(missing_ok=True)
        _write_json(self.plan_path, self.plan())
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("ab") as stream:
            self.process = self.popen([sys.executable, "-m", "woof.hex.member_pool", str(self.plan_path)],
                                      stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=self.env)
        return self

    def finish(self, lost: Sequence[str] = ()) -> dict[str, dict[str, Any]]:
        """No more frames will come: every hour still unwritten is written, then ``{id: the member's pool record}``.
        ``lost``: the members whose forecast failed; their hours so far stay and nothing waits for more."""
        _write_json(self.closed_path, {"lost": sorted(lost)})
        code = self.process.wait() if self.process is not None else None
        try:
            rows = {row["id"]: row for row in
                    json.loads((self.run / "member-pool.json").read_text(encoding="utf-8"))["members"]}
        except (OSError, ValueError, KeyError):
            rows = {}
        out = {}
        for member in self.members:
            key = member["key"]
            row = rows.get(key) or {}
            record: dict[str, Any] = {"folder": str(self.run / "members" / key / "pool"),
                                      "frames": len(row.get("hours") or ()), "columns": row.get("column_files", 0),
                                      "lattice": self.lattice.window}
            if row.get("error"):
                record["error"] = row["error"]
            elif key not in lost and not record["frames"]:
                record["error"] = (f"the pool writer exited {code} and wrote no hour; see {self.log}" if code else
                                   "its forecast closed no frame at or after the roster's cycle")
            if row.get("columns_missing"):
                record["columns_missing"] = row["columns_missing"][:6]
            out[key] = record
        return out

    def stop(self) -> None:
        """The door is leaving without its forecasts: the writer ends with it."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()


def _renderer() -> str | None:
    """The ensemble renderer this install resolves, named to the collector (which draws nothing here)."""
    try:
        from woof import rustwx

        from . import render_door
        return str(rustwx.find_ensemble_product_renderer(render_door.resolve_renderer_exe(None)))
    except Exception:  # noqa: BLE001 - no map is drawn by this process
        return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m woof.hex.member_pool", description=__doc__.splitlines()[0])
    parser.add_argument("plan", type=Path, help="the plan the ensemble door wrote (member-pool-plan.json)")
    arguments = parser.parse_args(argv)
    try:
        document = run_writer(arguments.plan)
    except MpasPortError as error:
        print(f"woof hex: {error}", file=sys.stderr, flush=True)
        return 2
    return 1 if any(row["error"] for row in document["members"]) else 0


__all__ = ["Lattice", "MemberPoolError", "PoolBeside", "core_mask", "lattice_for", "lattice_from_experiment",
           "lattice_from_roster", "member_record", "run_writer", "write_record"]


if __name__ == "__main__":
    raise SystemExit(main())
