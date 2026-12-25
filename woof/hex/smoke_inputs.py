# SPDX-License-Identifier: Apache-2.0
"""``--smoke``: NOAA's wildfire smoke on an RRFS suite, with the fires of the RAVE hourly product.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.13): the RRFS suites carry NOAA's smoke scheme on the GPU, but no page said how
to turn it on. It takes eleven namelist options in two groups, and with them alone the forecast ran with no fires,
because nothing put emissions into the fields the scheme reads. ``--smoke`` sets the options NOAA's RRFS workflow sets
for smoke, fetches the RAVE fire files, maps them onto the run's mesh, and puts each hour's fires into the scheme.

What a run gets (MPAS-Model-rrfs 44c0849, SMOKE 5d2c71e2):

* ``e_bb_in`` (ug m-2 s-1), the PM2.5 mass flux. The scheme reads it on the first step and on each plume call, once an
  hour, and carries that emission until the next (mpas_smoke_wrapper.F90, ``ebu = e_bb_in`` under ``ktau == 1`` and the
  ``ebu_in`` of ``ebu_driver``).
* ``frp_in`` (W) and ``fre_in`` (W s), the fire's power and energy, read every step: they set the height of the plume.
  RAVE gives MW and MJ; the scheme works in W (its plume threshold is 1e7 W, and its own output line multiplies by 1e-6
  "UPP/MPASSIT expects FRP in MW").

Which hours are read: a forecast cannot know the fires after its start, so each forecast hour takes the same hour of
the day before the start, repeated for a longer run, as NOAA's workflow does (``EBB_DCYCLE`` -1 there). ``--smoke
observed`` takes the hour itself, for a past case. An hour RAVE published no file for takes the same hour one day earlier,
up to three days back, and the run says so.

On several cards of one machine (``--samehost-devices``) the forecast's own process fetches and maps each hour once, as
on one card, and writes which file each hour read to ``smoke-fires.json``; every card puts the fires of its own cells,
named by their global ids (MPAS ``indexToCellID``), into its fields. Rank threads share the one ``Fires``; a rank process,
which inherits :data:`FOLLOW_ENV` naming the folder, reads the record (``Follower``). The two smoke planes are gathered to
rank 0's global frame, as the wind maxima are.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

#: The smoke settings of NOAA's RRFS workflow (parm/chemistry/namelist.atmosphere with ush/chem_fcst.sh's smoke branch).
#: The Registry defaults leave the plume rise, the settling and both depositions off. ``ebb_dcycle`` is 1, the setting for
#: fires given hour by hour: at the pinned version only 1 reads ``frp_in`` and turns the emission rate into smoke, 2 wants
#: the averages of the day before, and any other number (the workflow of today writes -1) asks for fields never allocated.
OPTIONS = {
    "config_smoke_scheme": "'on'", "num_chem": "1", "ebb_dcycle": "1", "hwp_method": "2", "plumerise_opt": "1",
    "plume_wind_eff": "0", "plume_alpha": "0.05", "drydep_opt": "1", "pm_settling": "1", "wetdep_ls_opt": "1",
    "wetdep_ls_alpha": "0.5"}
SOURCE = "rave-3km"
#: What RAVE's fire power and energy are called in the source row, beside its PM2.5 mass.
FIRE = (("smoke", "kg m-2 s-1", 1e9), ("fire_power", "MW", 1e6), ("fire_energy", "MJ", 1e6))
#: The scheme's fields those three fill, with their pools.
FIELDS = (("emission_input", "e_bb_in"), ("diag_physics", "frp_in"), ("diag_physics", "fre_in"))
DAYS_BACK = 3
CHOICES = ("day-before", "observed")
#: The two planes a smoke run adds to its history. The packaged converter carries any field so named into the map files.
PLANES = ("smoke_surface_concentration", "smoke_column_mass")
FOLDER, RECORD = "smoke-fires", "smoke-fires.json"
#: How long a rank process waits for rank 0 to record an hour's fires (rank 0 may be fetching it).
FOLLOW_SECONDS = 1800.0
#: The fires folder of the running --smoke forecast, for its rank processes: their physics sees the pools' own argument
#: object, not the command's flags, so they learn of the fires from the environment they are started with.
FOLLOW_ENV = "WOOF_HEX_SMOKE_FIRES"
_ACTIVE = None
_FOLLOWER = None


def suites() -> set[str]:
    """The suite names whose table row carries the smoke scheme."""
    from .mpasphys.forecast_v842 import suite_route_providers
    return {name for _, row in suite_route_providers() if "smoke" in row.get("slots", {}) for name in row["suite_routes"]}


def bind(arguments) -> None:
    """The smoke options of ``--smoke``, added under whatever the run names itself, or why this run has no smoke.

    Every command that runs a forecast reads its flags through here while it plans (``forecast_v842.native_route``), so
    a run that cannot carry smoke is told before a mesh is built or a file fetched. A second call changes nothing."""
    items = list(getattr(arguments, "physics", None) or ())
    named = {str(item).partition("=")[0].strip().casefold(): str(item).partition("=")[2].strip() for item in items}
    namelist = getattr(arguments, "physics_namelist", None)
    if namelist is not None:
        from .config import parse_fortran_namelist
        for values in parse_fortran_namelist(Path(namelist).read_text()).values():
            named.update({key.casefold(): str(value) for key, value in values.items() if key.casefold() not in named})
    suite = str(getattr(arguments, "physics_suite", None) or named.get("config_physics_suite", "")).strip("'\" ")
    problem = _refusal(arguments, suite)
    if problem:
        raise ValueError(problem)
    if named.get("config_smoke_scheme", "'on'").strip("'\" ") == "off":
        raise ValueError("--smoke turns NOAA's smoke scheme on and this run also names config_smoke_scheme off; give one")
    arguments.physics = [*(f"{key}={value}" for key, value in OPTIONS.items() if key not in named), *items]


def _refusal(arguments, suite: str) -> str | None:
    """Why this run cannot carry the smoke scheme, in one sentence, or None."""
    if suite not in suites():
        return ("--smoke turns on NOAA's smoke scheme, which " + (f"the {suite} suite" if suite else "the default suite")
                + " does not carry: add --physics-suite hrrrv5")
    if getattr(arguments, "hosts", None) is not None or os.environ.get("WOOF_HEX_HOSTS"):
        return ("--smoke runs on the cards of one machine: the fires are mapped into the run's own folder, which the ranks "
                "on other hosts do not read")
    from .fullstep_lts_admission import moving_launch_switches
    if moving_launch_switches():
        return "--smoke runs on a mesh that stays where it is: the fires are mapped once onto the run's own cells"
    if getattr(arguments, "native_physics_library", None):
        return "--smoke puts the fires into the GPU route's own fields; a named native MPAS library reads its streams"
    return None


def start_time(path) -> datetime:
    """The start's own time: the ``xtime`` every init file carries, as the run itself reads it."""
    from .blend_start import init_valid_time
    try:
        return datetime.strptime(str(init_valid_time(path))[:19], "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        raise ValueError(f"--smoke needs the start's time, and {path} carries no readable xtime") from None


def source_hour(valid: datetime, start: datetime, choice: str) -> datetime:
    """The hour of RAVE a forecast hour reads."""
    hour = valid.replace(minute=0, second=0, microsecond=0)
    if choice == "observed":
        return hour
    first = start.replace(minute=0, second=0, microsecond=0)
    while hour >= first:
        hour -= timedelta(days=1)
    return hour


def fire_row() -> dict:
    """The RAVE row with its fire power and energy beside its PM2.5 mass."""
    from .chem_emissions import source_row
    row = json.loads(json.dumps(source_row(SOURCE)))
    row["variables"] = [*(v for v in row["variables"] if v["species"] == "smoke"), *row.pop("fire_variables")]
    return row


def edge_distance(mesh) -> float:
    """How far (m) a fire may lie from the nearest cell centre and still be in that cell: the largest cell's own reach.

    A fire outside a region is nobody's: with a wider reach the cells of the region's edge would collect every fire
    within that distance outside it."""
    import netCDF4
    import numpy as np
    from .netcdf_lock import NETCDF
    with NETCDF, netCDF4.Dataset(str(mesh)) as data:
        area = float(np.max(data.variables["areaCell"][:]))
        radius = float(getattr(data, "sphere_radius", 6371229.0)) or 6371229.0
    return 0.75 * float(np.sqrt(area)) * 6371229.0 / radius


class Fires:
    """The run's fires, one mapped file for each forecast hour, prepared ahead of the hour that reads it."""

    def __init__(self, *, mesh, folder, start, choice, fetch=None, prepare=None):
        from . import chem_emissions
        self.mesh, self.folder, self.start, self.choice = Path(mesh), Path(folder), start, choice
        self._fetch, self._prepare = fetch or chem_emissions.fetch, prepare or chem_emissions.prepare
        self.row, self._reach = fire_row(), edge_distance(mesh)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="smoke-fires")
        self._hours: dict[datetime, object] = {}
        self._mapped: set[Path] = set()
        self.applied: datetime | None = None
        self.record: list[dict] = []
        # Rank threads of a run on several cards share this object: each card's hour, and the one record.
        self._lock = threading.Lock()
        self._entries: dict[datetime, dict] = {}
        self._held: dict[int, datetime] = {}

    def ask(self, valid: datetime):
        hour = valid.replace(minute=0, second=0, microsecond=0)
        if hour not in self._hours:
            self._hours[hour] = self._pool.submit(self._make, hour)
        return self._hours[hour]

    def _make(self, hour: datetime) -> dict:
        wanted = source_hour(hour, self.start, self.choice)
        problems = []
        for back in range(DAYS_BACK + 1):
            source = wanted - timedelta(days=back)
            stamp = source.strftime("%Y-%m-%dT%H:%M:%SZ")
            mapped = self.folder / f"fires.{source:%Y-%m-%d_%H}.nc"
            if mapped not in self._mapped:
                raw = self.folder / f"rave.{source:%Y%m%d%H}.nc"
                # What an earlier run in this folder left, finished or not, is made again for this run's mesh.
                for old in (*self.folder.glob(mapped.name + "*"), *self.folder.glob(raw.name + "*")):
                    old.unlink()
                try:
                    self._fetch(self.row, stamp, raw)
                    self._prepare(row=self.row, input=raw, mesh=self.mesh, output=mapped, valid_time=stamp,
                                  max_distance_m=self._reach)
                except FileNotFoundError as error:
                    # Only a file that was never published sends the hour a day back; a failed download or mapping
                    # stops here, so the run never reads another day's fires for a reason nobody sees.
                    problems.append(f"{stamp}: {error}")
                    continue
                finally:
                    raw.unlink(missing_ok=True)
                self._mapped.add(mapped)
            if back:
                print(f"SMOKE: RAVE has no file for {wanted:%Y-%m-%d %H} UTC; {hour:%Y-%m-%d %H} UTC reads "
                      f"{source:%Y-%m-%d %H} UTC", file=sys.stderr, flush=True)
            return {"hour": hour, "source": source, "file": mapped}
        raise ValueError(f"no RAVE fire file for {wanted:%Y-%m-%d %H} UTC or the same hour of the {DAYS_BACK} days "
                         "before it (" + "; ".join(problems) + ")")

    def arrays(self, made: dict) -> dict:
        """The scheme's three fields on the mesh's cells, in the scheme's units."""
        return arrays(made["file"])

    def first(self) -> None:
        """The first hour's fires, waited for before the run starts, with one line about them."""
        made = self.ask(self.start).result()
        values = self.arrays(made)
        burning = int((values["frp_in"] > 0).sum())
        print(f"SMOKE on: fires of RAVE {made['source']:%Y-%m-%d %H} UTC, {burning} of {values['frp_in'].size} cells "
              f"burning, {float(values['frp_in'].sum()) / 1e6:.0f} MW", flush=True)
        self.ask(self.start + timedelta(hours=1))

    def update(self, provider) -> None:
        """Put this model hour's fires into this card's fields; nothing between hours.

        On several cards each rank thread calls this with its own provider: the hour is chosen and recorded once, and
        each card takes the fires of its own cells."""
        hour, card = model_hour(provider), id(provider.session)
        if self._held.get(card) == hour:
            return
        with self._lock:
            entry = self._entries.get(hour) or self._choose(hour)
        if "file" in entry:
            put_fires(provider, arrays(entry["file"]))
        self._held[card] = hour

    def _choose(self, hour: datetime) -> dict:
        """The file this model hour reads, written to the record that every card follows."""
        try:
            made = self.ask(hour).result()
        except (OSError, ValueError, RuntimeError) as error:
            if self.applied is None:
                raise
            # The hour's fires are missing: the last hour's stay, and the run goes on.
            print(f"SMOKE keeps the fires of the hour before {hour:%Y-%m-%d %H} UTC: {error}", file=sys.stderr, flush=True)
            entry = {"model_hour": f"{hour:%Y-%m-%d_%H}", "kept": str(error)}
        else:
            entry = {"model_hour": f"{hour:%Y-%m-%d_%H}", "fires": f"{made['source']:%Y-%m-%d_%H}",
                     "file": str(made["file"])}
        self.applied = hour
        self._entries[hour] = entry
        self.record.append(entry)
        # Whole or not at all: a rank process reads this file while the run goes on.
        partial = self.folder / (RECORD + ".partial")
        partial.write_text(json.dumps({"source": SOURCE, "hours": self.choice, "read": self.record}, indent=2) + "\n")
        os.replace(partial, self.folder / RECORD)
        if "file" in entry:
            self.ask(hour + timedelta(hours=1))
        return entry

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class Follower:
    """A rank process of a run on several cards: each hour, the file rank 0 recorded, on this card's own cells.

    THE BREAKAGE THIS PREVENTS: the fires are fetched and mapped by the forecast's own process; a rank process held no
    ``Fires`` and would have run its part of the region with no fires at all."""

    def __init__(self, folder, *, wait_seconds: float = FOLLOW_SECONDS):
        self.folder, self.wait_seconds, self.held = Path(folder), float(wait_seconds), None

    def update(self, provider) -> None:
        hour = model_hour(provider)
        if hour == self.held:
            return
        entry = self.entry(hour)
        if "file" in entry:
            burning = put_fires(provider, arrays(entry["file"]))
            if self.held is None:
                print(f"SMOKE rank process {os.getpid()}: fires of RAVE {entry['fires']} UTC on {burning[0]} of {burning[1]} "
                      "cells of this card", file=sys.stderr, flush=True)
        self.held = hour

    def entry(self, hour: datetime) -> dict:
        key, deadline = f"{hour:%Y-%m-%d_%H}", time.monotonic() + self.wait_seconds
        while True:
            try:
                read = json.loads((self.folder / RECORD).read_text())["read"]
            except (OSError, ValueError, KeyError):
                read = []
            for entry in read:
                if entry.get("model_hour") == key:
                    return entry
            if time.monotonic() > deadline:
                raise RuntimeError(f"--smoke: rank 0 recorded no fires for {hour:%Y-%m-%d %H} UTC in "
                                   f"{self.folder / RECORD} within {self.wait_seconds:.0f} s")
            time.sleep(0.2)


def model_hour(provider) -> datetime:
    # A step that is no whole number of seconds leaves the calendar a second short of the hour.
    now = datetime.fromisoformat(str(provider.session.arguments.calendar["current_date"]).replace("_", "T")) + timedelta(seconds=1)
    return now.replace(minute=0, second=0, microsecond=0, tzinfo=timezone.utc)


def arrays(path) -> dict:
    """The scheme's three fields on the mesh's cells, in the scheme's units, from one mapped hour."""
    import numpy as np
    from .chem_emissions import read_fields
    values = read_fields(Path(path), [(name, unit) for name, unit, _ in FIRE])
    return {field: np.asarray(values[name], dtype=np.float32) * np.float32(factor)
            for (name, _, factor), (_, field) in zip(FIRE, FIELDS)}


def put_fires(provider, values: dict) -> tuple[int, int]:
    """The fires of the cells this card holds, found by their global ids (MPAS ``indexToCellID``, one-based).

    Returns how many of this card's cells burn, and how many cells it holds."""
    import numpy as np
    cells = None
    for pool, field in FIELDS:
        held = provider.native._authority(pool, field, 1)
        if cells is None:
            ids = provider["mesh"]["indexToCellID"]
            ids = np.asarray(ids.get() if hasattr(ids, "get") else ids, dtype=np.int64).reshape(-1)
            if ids.size < held.shape[-1]:
                raise ValueError(f"the smoke scheme holds {held.shape[-1]} cells and the mesh names {ids.size}")
            cells = ids[:held.shape[-1]] - 1
            if cells.size and (cells.min() < 0 or cells.max() >= values[field].size):
                raise ValueError(f"the smoke scheme's cells reach global cell {int(cells.max()) + 1} and the mapped fires "
                                 f"hold {values[field].size}")
        held[..., :] = provider.cp.asarray(values[field][cells], dtype=held.dtype)
    return int((values["frp_in"][cells] > 0).sum()), int(cells.size)


def start(arguments) -> None:
    """Prepare the first hour and hand the fires to the scheme (``update``, called before each smoke call)."""
    global _ACTIVE
    if not getattr(arguments, "smoke", None) or getattr(arguments, "preflight", False):
        return
    init = getattr(arguments, "init", None)
    if init is None:
        raise ValueError("--smoke maps the fires onto the start's own cells: it needs --init")
    fires = Fires(mesh=getattr(arguments, "grid", None) or init, folder=Path(arguments.out) / FOLDER,
                  start=start_time(init), choice=arguments.smoke)
    try:
        fires.first()
    except BaseException:
        fires.close()
        raise
    _ACTIVE = fires
    os.environ[FOLLOW_ENV] = str(fires.folder)


def update(provider) -> None:
    """The hour's fires, when this run has ``--smoke``: from ``Fires`` where it was started, else from its record."""
    global _FOLLOWER
    if _ACTIVE is not None:
        _ACTIVE.update(provider)
        return
    folder = os.environ.get(FOLLOW_ENV)
    if folder:
        if _FOLLOWER is None:
            _FOLLOWER = Follower(folder)
        _FOLLOWER.update(provider)


def planes(pm, zgrid, cells: int) -> dict:
    """The smoke at the ground (ug m-3) and in the whole column (kg m-2), from the scheme's PM2.5 on every level.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.15): the scheme's PM2.5 is a field of every level, which no map draws, so
    a run with smoke ended with no map of its smoke."""
    held = pm[:, :cells].clip(0.0)
    column = (held * (zgrid[1:, :cells] - zgrid[:-1, :cells])).sum(axis=0) * 1.0e-9
    return dict(zip(PLANES, ((held[0], ("nCells",), "ug m-3"), (column, ("nCells",), "kg m-2"))))


def attach_output(diagnostics, output, *, arguments=None, halo=None) -> None:
    """Add :data:`PLANES` to every history frame of a ``--smoke`` run.

    On several cards every rank arms them (the frame gather is a collective) and rank 0 writes the global frame from
    every rank's owned cells, as the wind maxima do."""
    if _ACTIVE is None and (not getattr(arguments, "smoke", None) or getattr(arguments, "preflight", False)):
        return
    cp, dims = diagnostics.cp, diagnostics.session.layout.dimensions
    pool = next(row["pool"] for row in diagnostics.session.layout.fields if row["pool_name"] == "PM2_5")
    previous = getattr(output, "extra_history", None)
    execution = None if halo is None else getattr(halo, "execution", None)

    def extra_history():
        cells = int(dims["nCells"] if execution is None else dims["nCellsSolve"])
        made = planes(diagnostics.authority(pool, "PM2_5"), diagnostics.authority("mesh", "zgrid"), cells)
        fields = {name: (cp.asnumpy(values), axes, unit) for name, (values, axes, unit) in made.items()}
        if execution is not None:
            from .hailcast import gather_to_rank0
            fields = gather_to_rank0(execution.comm, execution.rank, execution.partition.cell_l2g, cells,
                                     int(execution.global_layout.dimensions["nCells"]), fields)
        return {**(previous() if previous else {}), **fields}

    output.extra_history = extra_history


def product_slugs(forecast_dir) -> tuple[str, ...]:
    """The maps of a ``--smoke`` run, by the name the map store gives :data:`PLANES`."""
    ran = (Path(forecast_dir) / FOLDER / RECORD).is_file()
    return tuple("var:wrf_" + name for name in PLANES) if ran else ()


def stop() -> None:
    global _ACTIVE, _FOLLOWER
    _FOLLOWER = None
    os.environ.pop(FOLLOW_ENV, None)
    if _ACTIVE is not None:
        _ACTIVE.close()
        _ACTIVE = None


__all__ = ["CHOICES", "FIELDS", "FOLLOW_ENV", "Fires", "Follower", "OPTIONS", "PLANES", "arrays", "attach_output", "bind", "planes",
           "product_slugs", "put_fires", "source_hour", "start", "stop", "update"]
