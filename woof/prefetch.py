"""``woof fetch --prefetch CONFIG``: download, all at once, every large
first-use file a configuration's preparation will read.

Why: on a rented machine the card waits while preparation downloads its
files one after another.  On 3 Dec 2026 the 200 m domain's static build
sat on one core waiting for a 2.28 GB land-cover file while 127 cores and
the card did nothing.  This form starts every download the configuration
needs side by side, before the card is wanted, and prints what it fetched,
how big, how long and how fast.

What it covers (the static, terrain, geography and table doors):

* geography: the WPS_GEOG datasets and published static files the
  configuration reads (the same plan as ``woof fetch-geog --config``);
* lookup tables (``woof fetch-tables``);
* WRF's monthly aerosol climatology (``woof fetch-tables --wif``) when a
  domain runs aerosol-aware Thompson with external boundaries, the default
  suite finer than 4 km;
* for each domain the ``[static.highres]`` overlay reaches: its terrain
  tiles, its land-cover file and its SoilGrids windows, into the same
  cache the run reads them from.

Forcing (the analyses and boundaries) is not part of it: it is named by
``[case_data] forcing`` or fetched with ``woof fetch --source ...``.

Nothing here downloads a byte itself: each job calls the door the run
calls, so what is fetched is exactly what the run will find in its cache.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Job:
    label: str
    run: object            # () -> (bytes_fetched, detail)


@dataclass
class Done:
    label: str
    seconds: float
    bytes: int
    detail: str
    error: str | None = None

    def line(self) -> str:
        if self.error is not None:
            return f"  FAILED  {self.label}: {self.error}"
        rate = (f", {self.bytes / max(self.seconds, 1e-9) / 1e6:.1f} MB/s"
                if self.bytes else "")
        size = (f"{self.bytes / 1e9:.2f} GB" if self.bytes >= 1e8
                else f"{self.bytes / 1e6:.1f} MB")
        return (f"  ok      {self.label}: {size} downloaded in "
                f"{self.seconds:.1f} s{rate}" + (f"; {self.detail}" if self.detail else ""))


def _file_sizes(root: Path, skip=()) -> dict[str, int]:
    """Every file under ``root`` and its size, leaving out the folders in ``skip``."""

    sizes: dict[str, int] = {}
    skipped = {os.path.normpath(str(path)) for path in skip}
    for folder, folders, files in os.walk(root):
        folders[:] = [name for name in folders
                      if os.path.normpath(os.path.join(folder, name)) not in skipped]
        for name in files:
            path = os.path.join(folder, name)
            try:
                sizes[path] = os.lstat(path).st_size
            except OSError:
                continue
    return sizes


def _command_job(label: str, argv: list[str], roots=(), skip=()) -> Job:
    """A door that exists as its own command, run as its own process.

    ``roots`` are the folders the door stages into.  What it downloaded is
    counted as what it put there: the bytes of every file it added or
    grew.  Counted as nothing, the geography, the tables and the aerosol
    climatology were reported as 0.0 MB and the whole prefetch as 0.00 GB
    after about 1.7 GB had landed.  ``skip`` holds folders inside a root
    that another job stages into at the same time.
    """

    folders = [Path(root) for root in roots]

    def run():
        before = {}
        for root in folders:
            before.update(_file_sizes(root, skip))
        result = subprocess.run(argv, capture_output=True, text=True)
        if result.returncode != 0:
            tail = " ".join((result.stderr or result.stdout).split())[-600:]
            raise RuntimeError(f"`{shlex.join(argv[2:])}` exited "
                               f"{result.returncode}: {tail}")
        after = {}
        for root in folders:
            after.update(_file_sizes(root, skip))
        grown = {path: size - before.get(path, 0) for path, size in after.items()
                 if size > before.get(path, 0)}
        where = ", ".join(str(root) for root in folders) or "no folder named"
        return sum(grown.values()), (f"`{shlex.join(argv[2:])}` finished; "
                                     f"{len(grown)} file(s) new or grown in {where}")
    return Job(label, run)


def _geography_root(config_path: Path) -> Path | None:
    from woof.geog_assets import config_geog_root

    try:
        return config_geog_root(config_path)
    except (OSError, ValueError):
        return None   # the job itself names what is wrong with the config


def _table_roots() -> list[Path]:
    """The folders ``woof fetch-tables`` stages into: the user's table
    cache and every folder a table family's variable moves it to."""

    names = ("WOOF_TABLE_ROOT", "WOOF_THOMPSON_TABLE_ROOT", "WOOF_TEMPO_TABLE_ROOT",
             "WOOF_CAM_TABLE_ROOT")
    try:
        from woof.physics_compat import THOMPSON_TABLE_ROOT_ENV
        names = tuple(dict.fromkeys((*names, THOMPSON_TABLE_ROOT_ENV)))
    except ImportError:
        pass
    roots = [Path.home() / ".woof" / "tables"]
    roots += [Path(value).expanduser() for value in
              (os.environ.get(name, "").strip() for name in names) if value]
    return list(dict.fromkeys(roots))


def _wif_root() -> Path:
    from woof.ingest.wif_dataset import resolve_wif_data_root

    return resolve_wif_data_root()


def _highres_jobs(config_path: Path) -> list[Job]:
    """One job per high-resolution file set a domain's overlay will read."""
    import tomllib

    from woof.case_data import load_experiment_case
    from woof.experiment import load_experiment
    from woof.static import highres_fetch as hf
    from woof.static import highres_production as hp
    from woof.static.projection import grids_from_projection_config

    try:
        tables = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        tables = {}   # the case-data loader below names what is wrong
    if "case_data" in tables or "fetch" not in tables:
        exp, data = load_experiment_case(config_path, require_inputs=False)
        config = getattr(data, "static_highres", None)
    else:
        # A prepared-route configuration (a [fetch] table, as `woof domain`
        # writes): its preparation reads the overlay through
        # load_static_highres, and the case-data loader refuses it for
        # having no [case_data].  Breakage it closes: `woof fetch
        # --prefetch` stopped with that refusal on every config `woof
        # domain` writes, the plain 3 km one included.
        exp = load_experiment(config_path)
        config = hp.load_static_highres(config_path)
    if config is None or not getattr(config, "enabled", False):
        return []
    jobs: list[Job] = []
    seen: set[tuple] = set()
    terrain_done: list[tuple] = []
    for domain, grid in zip(exp.domains, grids_from_projection_config(exp)):
        label = f"d{int(domain.grid_id):02d}"
        if not hp._scope_reaches(config, grid):
            continue
        cfg = hp.grid_highres_config(config, grid)
        cache = Path(cfg.cache_root)
        bbox = hf.domain_footprint(grid, hp.HALO)
        mode, coverage = hp._resolve_plan(cfg, bbox)
        terrain = {"usgs-3dep-13as": hf.fetch_three_dep_tiles,
                   "copernicus-dem-glo30": hf.fetch_copernicus_dem_tiles,
                   }.get(coverage.source_id)
        if terrain is None and coverage.source_id.startswith("srtm"):
            terrain = hf.fetch_srtm_gl1_tiles
        # A nest's tiles are a subset of its parent's when its footprint
        # lies inside the parent's: one job fetches them, and a second
        # would only wait on the first one's file locks.
        covered = any(source_id == coverage.source_id and where == cache
                      and earlier.contains(bbox)
                      for source_id, where, earlier in terrain_done)
        terrain_done.append((coverage.source_id, cache, bbox))
        if terrain is not None and not covered:
            def run_terrain(terrain=terrain, bbox=bbox, cache=cache):
                tiles, absent = terrain(bbox, cache)
                moved = sum(t.bytes for t in tiles if not t.cache_hit)
                return moved, (f"{len(tiles)} tile(s), "
                               f"{sum(1 for t in tiles if t.cache_hit)} already "
                               f"cached, {len(absent)} not published")
            jobs.append(Job(f"{label} terrain ({coverage.source_id})",
                            run_terrain))
        if mode != "all":
            continue
        source = hp._select_landcover(cfg)
        year, _ = source.year_for(exp.start_time.date())
        key = ("landcover", source.source_id, year, str(cache))
        if key not in seen:
            seen.add(key)

            def run_landcover(source=source, year=year, cache=cache):
                downloaded, raster = hf.fetch_landcover(source, year, cache)
                moved = sum(d.bytes for d in downloaded if not d.cache_hit)
                return moved, f"{raster.path}"
            jobs.append(Job(f"land cover ({source.source_id} {year})",
                            run_landcover))
        if getattr(cfg, "soil_source", "soilgrids") == "soilgrids":
            def run_soil(bbox=bbox, cache=cache):
                windows = hf.fetch_soilgrids(bbox, cache)
                return int(getattr(windows, "bytes_moved", 0)), \
                    f"{len(windows)} window(s)"
            jobs.append(Job(f"{label} soil (SoilGrids)", run_soil))
    return jobs


def _wif_jobs(config_path: Path, exe: list[str]) -> list[Job]:
    """The aerosol climatology job, when the configuration's run stages it.

    Breakage it closes: since 3.0.11 a plain run finer than 4 km takes the
    aerosol-aware Thompson suite, which reads the 225 MB monthly aerosol
    climatology, and `woof fetch --prefetch` did not list it, so a machine
    prefetched "everything" and still downloaded it at the run.  Asked with
    the run door's own function, so the two cannot disagree; a config that
    does not load is left to the geography job, which names why.
    """
    import tomllib

    from woof.experiment import load_experiment
    from woof.preparation_assets import wif_cache_domains

    try:
        experiment = load_experiment(config_path)
        fetch = tomllib.loads(config_path.read_text(encoding="utf-8")).get("fetch") or {}
    except Exception:  # noqa: BLE001 - see above
        return []
    if fetch.get("wif") is False or not wif_cache_domains(experiment):
        return []
    return [_command_job("aerosol climatology (fetch-tables --wif --wif-only)",
                         [*exe, "fetch-tables", "--wif", "--wif-only"], roots=[_wif_root()])]


def plan(config_path: Path, *, gpuwm_argv0: list[str] | None = None) -> list[Job]:
    exe = gpuwm_argv0 or [sys.executable, "-m", "woof"]
    geography = _geography_root(config_path)
    tables = _table_roots()
    # Each job counts its own folders; one that lies inside another job's
    # is left to that job, since both run at once.
    others = [root for root in (geography, _wif_root()) if root is not None]
    jobs = [
        _command_job("geography (fetch-geog --config)",
                     [*exe, "fetch-geog", "--config", str(config_path)],
                     roots=[geography] if geography is not None else [],
                     skip=[*tables, _wif_root()]),
        _command_job("lookup tables (fetch-tables)", [*exe, "fetch-tables"],
                     roots=tables, skip=others),
    ]
    return jobs + _wif_jobs(config_path, exe) + _highres_jobs(config_path)


def run_jobs(jobs: list[Job], *, workers: int | None = None,
             progress=print) -> list[Done]:
    done: list[Done] = []
    if not jobs:
        return done
    with ThreadPoolExecutor(max_workers=workers or len(jobs),
                            thread_name_prefix="prefetch") as pool:
        started = {}
        futures = {}
        for job in jobs:
            started[job.label] = time.monotonic()
            futures[pool.submit(job.run)] = job
        for future in as_completed(futures):
            job = futures[future]
            seconds = time.monotonic() - started[job.label]
            try:
                moved, detail = future.result()
                item = Done(job.label, seconds, int(moved or 0), str(detail))
            except Exception as error:  # noqa: BLE001 - every job is reported
                item = Done(job.label, seconds, 0, "",
                            error=" ".join(str(error).split())[:800])
            done.append(item)
            progress(item.line())
    return done


def prefetch_main(config, *, progress=print) -> int:
    config_path = Path(config).expanduser().resolve()
    jobs = plan(config_path)
    progress(f"prefetch {config_path.name}: {len(jobs)} download job(s) "
             "started side by side: " + ", ".join(job.label for job in jobs))
    began = time.monotonic()
    done = run_jobs(jobs, progress=progress)
    wall = time.monotonic() - began
    moved = sum(item.bytes for item in done)
    failed = [item for item in done if item.error is not None]
    progress(f"prefetch {config_path.name}: {moved / 1e9:.2f} GB downloaded "
             f"in {wall:.1f} s of wall time "
             f"({moved / max(wall, 1e-9) / 1e6:.1f} MB/s together); "
             + (f"{len(failed)} job(s) FAILED, see above" if failed
                else "everything this configuration's preparation reads "
                     "is in place"))
    return 1 if failed else 0
