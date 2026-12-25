"""Public website-style soundings; Python discovers files and drives Rust."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from pathlib import Path

from woof.products_missing import DOES_NOT_LOAD, loader_words
import re
import subprocess
import sys
import tempfile

ABI = "gpuwm-soundings.v1 plain-run png json html"


ENV = "WOOF_SOUNDINGS"
#: auto (the CPU rasteriser for a batch of up to 8 pictures per CPU thread, else GPU, else the CPU rasteriser),
#: gpu (every batch on the GPU, refuse without one) or cpu.
RENDERER_ENV = "GPUWM_SOUNDINGS_RENDERER"
#: Window settings a caller sets for every sounding a run draws, as a JSON object (e.g. {"brand": "WOOF Regional",
#: "init": "2026-10-22T00:00Z"}): how a host that launches `woof ensemble` labels the soundings the ensemble cuts.
#: A setting passed to render_run (or --setting) wins over the same key here.
SETTINGS_ENV = "WOOF_SOUNDINGS_SETTINGS"


def env_settings() -> dict:
    text = os.environ.get(SETTINGS_ENV, "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except ValueError as e:
        raise ValueError(f"{SETTINGS_ENV} is not a JSON object: {e}") from None
    if not isinstance(value, dict):
        raise ValueError(f"{SETTINGS_ENV} must be a JSON object of window settings")
    return {str(k): str(v) for k, v in value.items()}


def find_binary() -> Path | None:
    """The sounding renderer: the override, a checkout build, or the staged copy.

    ``None`` when nothing is staged; ``FileNotFoundError`` when the override
    names a file that is not there, so the gap is reported at its cause
    rather than as a missing build.  Whether the build is current is the
    door's own question, :func:`probe`.
    """
    from woof.bridges import (RUSTWX_CRATE_RELATIVE, accept_resolved,
                               default_bridge_dir, executable_name, packaged_bridge_dir)
    root = Path(__file__).resolve().parent.parent
    filename = executable_name("rw_soundings")
    override = os.environ.get(ENV)
    if override:
        candidate = Path(override)
        if not candidate.is_file():
            raise FileNotFoundError(f"{ENV}={override} names a file that is not there")
        return accept_resolved(candidate.resolve())
    candidates = [root / RUSTWX_CRATE_RELATIVE / "target" / kind / filename
                  for kind in ("release", "debug")]
    candidates += [root / "libexec" / "bridges" / filename,
                   packaged_bridge_dir() / filename, default_bridge_dir() / filename]
    for candidate in candidates:
        if candidate.is_file():
            return accept_resolved(candidate.resolve())
    # On demand since 2.9.3 (not in recast-woof-rda): staged from this release's bundle on first use.
    from woof.bridges import fetch_on_demand
    if fetch_on_demand("rw_soundings") and (default_bridge_dir() / filename).is_file():
        return accept_resolved((default_bridge_dir() / filename).resolve())
    return None


def probe(path) -> tuple[bool, str]:
    """Does this build answer the ``--abi`` line ``woof soundings`` refuses by?"""
    try:
        result = subprocess.run([str(path), "--abi"], capture_output=True, text=True, timeout=30)
    except OSError as error:
        return False, f"it {DOES_NOT_LOAD}: {error}"
    needs = loader_words(result.stderr) if result.returncode else None
    if needs:
        return False, f"it {DOES_NOT_LOAD}: {needs}"
    if result.returncode or ABI not in result.stdout:
        return False, f"--abi does not report {ABI!r}; rebuild rw-soundings"
    return True, f"--abi reports {ABI!r}"


def device(path) -> tuple[bool, str]:
    """Which device renders would use; the renderer creates a real one to say.

    ``(True, "gpu ...")`` or ``(True, "cpu rasteriser (<why no GPU, e.g. the
    Vulkan loader libvulkan1 is missing>)")``; ``(False, cause)`` only when no
    device at all can draw (``GPUWM_SOUNDINGS_RENDERER=gpu`` on a host without
    one) or the build predates the probe.
    """
    try:
        result = subprocess.run([str(path), "--probe-device"], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return False, "--probe-device did not answer in 120 s"
    line = next((row for row in result.stdout.splitlines() if row.startswith("render device: ")), None)
    if result.returncode or line is None:
        cause = _cause(result.stderr) or "--probe-device is not supported; rebuild rw-soundings"
        return False, cause
    return True, line.removeprefix("render device: ")


def _cause(stderr: str) -> str:
    """The renderer's own ``soundings: <cause>`` line, else its last line."""
    rows = [row.strip() for row in (stderr or "").splitlines() if row.strip()]
    named = [row.removeprefix("soundings: ") for row in rows if row.startswith("soundings: ")]
    return named[-1] if named else rows[-1] if rows else ""


class RendererUnavailable(FileNotFoundError):
    """No sounding renderer on this install: not built, not staged and not fetched on demand, or one that does not
    load here (built against a newer system library: every hour would fail the same way).

    A ``FileNotFoundError``, as before, so every caller that caught that still does. The live column store tells it
    apart from a write that failed (:mod:`woof.live_columns`): with no renderer there is no store to complete."""


def binary() -> Path:
    found = find_binary()
    if found is None:
        # Same shape as woof.obs.frontdoor.FrontDoor.require: say why the
        # on-demand staging failed (a 404 for an unpublished bundle, no
        # network, a pin mismatch) and give the remedy true for THIS install
        # (a pip install has no tools/rustwx to cargo-build).
        from woof.bridges import (RUSTWX_CRATE_RELATIVE, artifact_remedy, executable_name,
                                   on_demand_failure, rustwx_build_hint)
        failure = on_demand_failure("rw_soundings")
        raise RendererUnavailable(
            "the sounding renderer (rw_soundings) is not built or not found"
            + (f"; {failure}" if failure else "") + ".\n"
            + artifact_remedy(env_var=ENV, filename=executable_name("rw_soundings"),
                              subject="the sounding renderer",
                              crate_relative=RUSTWX_CRATE_RELATIVE,
                              one_liner=rustwx_build_hint(), artifact="rw_soundings"))
    ok, evidence = probe(found)
    if not ok and DOES_NOT_LOAD in evidence:
        raise RendererUnavailable(f"the sounding program (rw_soundings) {evidence.removeprefix('it ')}")
    if not ok:
        raise RuntimeError(f"{found} does not support this sounding request ({evidence})")
    return found


STATION_TABLE = Path(__file__).resolve().parent / "data" / "stations" / "world-stations.v1.json"


def known_site(code: str) -> tuple[float, float] | None:
    """``(lat, lon)`` of an airport's ICAO or IATA code (KOUN, OUN) or a radiosonde site's WMO number (72357), from
    the packaged public-domain table (tools/build_station_table.py), or None."""
    global _SITES
    if _SITES is None:
        table = json.loads(STATION_TABLE.read_text(encoding="utf-8"))
        _SITES = (table["stations"], table["aliases"])
    sites, aliases = _SITES
    key = code.strip().upper()
    row = sites.get(aliases.get(key, key))
    return None if row is None else (float(row[0]), float(row[1]))


_SITES = None


def point(text: str, stations=None) -> dict:
    """LAT,LON, NAME=LAT,LON, an ID from a user-supplied station catalogue, or an airport or sounding-site code."""
    label, sep, coordinates = text.partition("=")
    if not sep:
        coordinates = text
        if stations and text.upper() in stations:
            coordinates = ",".join(map(str, stations[text.upper()][:2]))
        elif "," not in text and (site := known_site(text)) is not None:
            coordinates = f"{site[0]},{site[1]}"
    try:
        lat, lon = map(float, coordinates.split(","))
    except ValueError:
        raise ValueError(f"point {text!r} needs LAT,LON, NAME=LAT,LON, an airport's ICAO or IATA code, a sounding "
                         "site's WMO number, or an ID in --stations JSON") from None
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"invalid latitude/longitude for {text!r}")
    return {"label": label if sep or coordinates != text else f"{lat:g},{lon:g}",
            "lat": lat, "lon": lon}


@contextlib.contextmanager
def _netcdf_locks():
    """woof's process-wide netCDF lock, and woof hex's first when hex is loaded.

    THE BREAKAGE: woof hex draws each map view's column store from its own thread and holds its own lock
    (``woof.hex.netcdf_lock.NETCDF``, every hex since 0.4.4) around the netCDF calls it makes; this open took neither,
    so two views of a global run were inside HDF5 at once and the process died (SIGSEGV in netCDF4's HDF5, a CUDA 12
    and a CUDA 13 recording of 21 Dec 2026).  Hex releases already published cannot take woof's lock, so woof takes
    theirs."""
    from woof.io.netcdf_serialization import netcdf4_session
    hex_lock = getattr(sys.modules.get("woof.hex.netcdf_lock"), "NETCDF", None)
    with contextlib.ExitStack() as stack:
        if hex_lock is not None:
            stack.enter_context(hex_lock)
        stack.enter_context(netcdf4_session())
        yield


def _carries_sounding_state(path: Path) -> bool:
    """Whether a netCDF history file holds every field a sounding is drawn from (the column writer's own list)."""
    from netCDF4 import Dataset
    from woof.live_columns import STATE_FIELDS
    try:
        with _netcdf_locks(), Dataset(path) as dataset:
            return all(name in dataset.variables for name in STATE_FIELDS)
    except OSError:  # not netCDF: the renderer reads it as it always did
        return True


def _state_frames(run: Path, files: list[Path]) -> list[Path]:
    """``files`` without the netCDF histories that carry no 3-D state, said once.

    THE BREAKAGE: a run that saves light surface files between its full hours (``[history]`` subsets by lead) handed
    every file to the renderer, which stopped at the first light one, so no sounding of the run could be drawn, the
    full hours' included."""
    netcdf = [path for path in files if path.suffix not in (".rws", ".wcol")]
    light = [path for path in netcdf if not _carries_sounding_state(path)]
    if not light:
        return files
    kept = [path for path in files if path not in set(light)]
    stamps = sorted(m[0] for m in (re.search(r"\d{4}-\d{2}-\d{2}_\d{2}[:_]\d{2}[:_]\d{2}", p.name)
                                   for p in kept if p.suffix not in (".rws", ".wcol")) if m)
    if not kept:
        raise ValueError(f"none of the {len(light)} history files in {run} carries the 3-D state a sounding is drawn "
                         "from (they are light surface frames); save full frames at the hours wanted, or draw from "
                         "the run's column store (columns/)")
    span = f" ({stamps[0]} to {stamps[-1]})" if stamps else ""
    print(f"soundings: {len(light)} of {len(netcdf)} history files in {run} carry no 3-D state (light surface frames) "
          f"and are skipped; the soundings come from the other {len(kept)}{span}", file=sys.stderr)
    return kept


def inventory(run: Path, *, domain=None) -> list[dict]:
    """Plain single-run, members/<id>/..., rw-store v1 folders, and column stores (``*.wcol``)."""
    run = Path(run).resolve()
    if not run.exists():
        raise FileNotFoundError(run)
    files = [run] if run.is_file() else sorted(run.rglob("wrfout*"))
    files = [p for p in files if p.is_file() and (p.name.startswith("wrfout") and
             p.suffix not in {".json", ".partial", ".tmp", ".lock"} or p.suffix in (".rws", ".wcol"))]
    if run.is_dir():
        # A resumed run writes the frames after its checkpoint again in its own segment folder.
        from woof.stage_reuse import drop_superseded_frames
        files = drop_superseded_frames(run, files)
    if not files and run.is_dir():
        files = sorted(run.rglob("*.rws"))
    if not files and run.is_dir():
        # The any-point column store (rw-store v2): a run that keeps no histories, such as a default ensemble,
        # still has every member's columns under columns/members/<member>/<domain>/.
        files = sorted(run.rglob("*.wcol"))
    files = _state_frames(run, files)
    rows = []
    for path in files:
        relative = path.relative_to(run if run.is_dir() else run.parent)
        parts = relative.parts
        if any(part.startswith(".") for part in parts[:-1]):
            continue
        match = re.search(r"(?:wrfout_)?(d\d{2}(?:-\d+(?:\.\d+)?km)?)", path.name)
        domains = [p for p in parts[:-1] if re.fullmatch(r"d\d{2}(?:-\d+(?:\.\d+)?km)?", p)]
        selected_domain = domains[-1] if domains else match[1] if match else "d01"
        if domain and selected_domain != domain:
            continue
        member = "det"
        if "members" in parts:
            pos = parts.index("members")
            if pos + 1 < len(parts) - 1:
                member = parts[pos + 1]
        else:
            labels = [p for p in parts[:-1] if re.fullmatch(r"(?:mem(?:ber)?|m)[_-]?\d+", p)]
            if labels:
                member = labels[-1]
        # Stored aggregate fields are not ensemble members.
        if any(p in {"mean", "spread", "min", "max", "render", "renders"} for p in parts[:-1]):
            continue
        rows.append({"path": str(path), "domain": selected_domain, "member": member})
    if not rows:
        raise ValueError(f"no wrfout, rw-store or column store sounding files found in {run}")
    return rows


#: The file a run with several grids of one forecast writes beside them (a global forecast's globe, continents and fine
#: region): every grid's column store, the finest first. Every store in it calls its own grid ``d01``.
VIEWS_NAME = "columns-index.json"


def views(run) -> list[dict]:
    """The grids of a run folder that lists its column stores in :data:`VIEWS_NAME`, finest first; [] for any other.

    Each row is the index's own (``view``, ``window``, ``bounds``, ``centre``, ``spacing_km``) with ``folder`` the store's
    absolute path. A folder that holds several forecasts, such as a set of members, is refused by name."""
    root = Path(run).resolve()
    if not root.is_dir():
        return []
    found = []
    for path in sorted(root.rglob(VIEWS_NAME)):
        if any(part.startswith(".") for part in path.relative_to(root).parts[:-1]):
            continue
        try:
            rows = json.loads(path.read_text(encoding="utf-8")).get("views") or []
        except (OSError, ValueError, AttributeError):
            continue
        rows = [{**row, "folder": str(path.parent / row["folder"])} for row in rows
                if isinstance(row, dict) and row.get("folder") and (path.parent / row["folder"]).is_dir()]
        if rows:
            found.append((path.parent, rows))
    if len(found) > 1:
        names = [str(folder.relative_to(root)) for folder, _ in found]
        raise ValueError(f"{run} holds {len(found)} forecasts; name one of them: " + ", ".join(names[:8])
                         + (" ..." if len(names) > 8 else ""))
    return found[0][1] if found else []


def view_holds(view: dict, lat: float, lon: float) -> bool:
    """Whether a row of :func:`views` covers a place, from its window. Near the edge of a projected window this is the
    window's rectangle on a plane about its centre, good to a few km; the renderer has the last word."""
    window = str(view.get("window") or "")
    if window == "global" or view.get("view") == "global":
        return True
    bounds = view.get("bounds")
    if bounds:
        west, south, east, north = map(float, bounds)
        return south <= lat <= north and (lon - west) % 360.0 <= (east - west) % 360.0 or east - west >= 360.0
    centre = view.get("centre") or {}
    half = [float(centre.get("half_extent_km") or 0.0)] * 2
    if window.startswith("region:"):
        try:
            clat, clon, width, height = map(float, window.partition(":")[2].split(",")[:4])
            centre, half = {"lat": clat, "lon": clon}, [width / 2.0, height / 2.0]
        except ValueError:
            pass
    if "lat" not in centre:
        return False
    a, b = math.radians(float(centre["lat"])), math.radians(lat)
    d = math.radians(lon - float(centre["lon"]))
    distance = 6371.2 * math.acos(max(-1.0, min(1.0, math.sin(a) * math.sin(b) + math.cos(a) * math.cos(b) * math.cos(d))))
    bearing = math.atan2(math.sin(d) * math.cos(b), math.cos(a) * math.sin(b) - math.sin(a) * math.cos(b) * math.cos(d))
    return abs(distance * math.sin(bearing)) <= half[0] and abs(distance * math.cos(bearing)) <= half[1]


#: What a run is drawn as when nothing is asked: the mean and the all-member view, and for a run that lists its members
#: (``ensemble-run.json``) each member too, so the page's picker can show every one. A single forecast draws one picture.
DEFAULT_MODES = ("mean", "all")
#: The mode that is every member of the run.
MEMBERS_MODE = "members"


def points_off_grid(points, experiment) -> dict[str, str]:
    """The requested points no domain of ``experiment`` holds, each with the reason, before anything is run.

    Reads the grids the run itself is placed by. A point on any domain is good (each domain draws the points it holds),
    and a run whose grids cannot be placed here names none: the renderer says it then."""
    from woof.static.projection import grids_from_projection_config
    try:
        grids = tuple(grids_from_projection_config(experiment))
    except Exception:  # noqa: BLE001 - an advance check; the renderer locates every point again
        return {}
    off = {}
    for value in points:
        place = point(value) if isinstance(value, str) else value
        inside = False
        for grid in grids:
            # Mass points 1 .. e_we - 1 and 1 .. e_sn - 1, as the renderer's locator takes them.
            i, j = (float(v) for v in grid.latlon_to_ij(place["lat"], place["lon"]))
            inside |= 1.0 <= i <= grid.e_we - 1 and 1.0 <= j <= grid.e_sn - 1
        if not inside:
            off[place["label"]] = (f"({place['lat']:g},{place['lon']:g}) is outside "
                                   + ("the domain" if len(grids) == 1 else f"all {len(grids)} domains"))
    return off


def render_run(run, *, points, out=None, modes=None, domain=None,
               interval_minutes=60, settings=None, threads=4):
    """Draw the soundings of a run folder. ``modes`` are drawn exactly as given: ``mean``, ``all``, ``members`` (every
    member) or a member's name; None draws :data:`DEFAULT_MODES`. A point off a domain is noted in the manifest's
    ``not_drawn`` rows and the others are drawn.

    A run with several grids of one forecast (:func:`views`) draws each point from the finest grid that covers it; the
    files go under that grid's name, and ``domain`` names one grid to draw from."""
    grids = views(run)
    if grids:
        return _render_views(run, grids, points=points, out=out, modes=modes, domain=domain,
                             interval_minutes=interval_minutes, settings=settings, threads=threads)
    exe = binary()
    resolved = [point(p) if isinstance(p, str) else p for p in points]
    labels = [re.sub(r"[^A-Za-z0-9_-]", "_", p["label"]) for p in resolved]
    if len(set(labels)) != len(labels):
        raise ValueError("point names must produce distinct output filenames")
    root = Path(run)
    output = Path(out) if out is not None else (root if root.is_dir() else root.parent) / "render"
    output.mkdir(parents=True, exist_ok=True)
    listing = member_listing(run)
    sources = inventory(Path(run), domain=domain)
    if modes is None:
        modes = (*DEFAULT_MODES, MEMBERS_MODE) if listing else DEFAULT_MODES
    # "members" becomes their names here, so a renderer built before it knew the word draws them too.
    members = sorted({row["member"] for row in sources})
    modes = tuple(dict.fromkeys(name for mode in modes
                                for name in (members if mode == MEMBERS_MODE else (mode,))))
    _draw(exe, sources, resolved, output, modes, interval_minutes, settings, threads)
    if listing:
        lineage_viewer(output, listing)
    return output / "soundings-manifest.json"


def _render_views(run, grids, *, points, out, modes, domain, interval_minutes, settings, threads):
    """:func:`render_run` for a run whose grids are listed in :data:`VIEWS_NAME`.

    THE BREAKAGE THIS PREVENTS (3.0.14): a global run's folder ended in ``RuntimeError: sounding renderer exited 1:
    duplicate input for member det at the same valid time``, since the globe's store and each continent's all call
    their grid d01; nothing said which folder to name instead."""
    exe = binary()
    resolved = [point(p) if isinstance(p, str) else p for p in points]
    if len({re.sub(r"[^A-Za-z0-9_-]", "_", p["label"]) for p in resolved}) != len(resolved):
        raise ValueError("point names must produce distinct output filenames")
    names = [str(grid.get("view")) for grid in grids]
    if domain is not None:
        if domain not in names:
            raise ValueError(f"{run} has no grid {domain!r}; it has {', '.join(names)}")
        grids = [grid for grid in grids if str(grid.get("view")) == domain]
    output = Path(out) if out is not None else Path(run) / "render"
    output.mkdir(parents=True, exist_ok=True)
    left, pictures, notes, why = list(resolved), [], [], {}
    for grid in grids:
        name = str(grid.get("view"))
        sources = [{**row, "domain": name} for row in inventory(Path(grid["folder"]))]
        for place in [p for p in left if view_holds(grid, p["lat"], p["lon"])]:
            # One point a call: the renderer's own locator settles a point on the grid's edge, and one it refuses is
            # taken from the next grid.
            try:
                _draw(exe, sources, [place], output, modes or ("mean",), interval_minutes, settings, threads)
            except RuntimeError as error:
                why[place["label"]] = f"{name}: {error}"
                continue
            document = json.loads((output / "soundings-manifest.json").read_text(encoding="utf-8"))
            if not document.get("pictures"):
                continue
            pictures += [{**row, "view": name} for row in document["pictures"]]
            notes += document.get("not_drawn", [])
            left.remove(place)
    if not pictures:
        raise RuntimeError("no sounding was drawn: " + "; ".join(
            why.get(p["label"]) or f"{p['label']} ({p['lat']:g},{p['lon']:g}) is outside {', '.join(names)}" for p in left))
    notes += [{"point": p["label"], "domain": ", ".join(names), "times": [],
               "reason": why.get(p["label"]) or f"({p['lat']:g},{p['lon']:g}) is outside every grid of the run"}
              for p in left]
    manifest = output / "soundings-manifest.json"
    manifest.write_text(json.dumps({"schema": "gpuwm-soundings.v1", "pictures": pictures, "not_drawn": notes}, indent=2)
                        + "\n", encoding="utf-8")
    return manifest


def _draw(exe, sources, resolved, output, modes, interval_minutes, settings, threads) -> None:
    """One call of the renderer; its cause line is the error's text."""
    request = {"sources": sources, "points": resolved,
               "out": str(output.resolve()), "modes": list(modes),
               "interval_minutes": interval_minutes, "settings": {**env_settings(), **(settings or {})},
               "threads": threads}
    # Request files are orchestration scratch, not retained machine-specific public metadata.
    with tempfile.TemporaryDirectory(prefix="gpuwm-soundings-") as temporary:
        path = Path(temporary) / "request.json"
        path.write_text(json.dumps(request), encoding="utf-8")
        # stderr is relayed line by line and its cause line kept, so a failure
        # names what broke instead of a bare exit status.
        from woof.map_units import environment
        process = subprocess.Popen([str(exe), str(path)], stderr=subprocess.PIPE, text=True,
                                   env=environment(dict(os.environ), [row["path"] for row in sources if "path" in row]))
        tail = []
        for row in process.stderr:
            sys.stderr.write(row)
            tail = (tail + [row])[-50:]
        returncode = process.wait()
    if returncode:
        cause = _cause("".join(tail))
        raise RuntimeError(f"sounding renderer exited {returncode}" + (f": {cause}" if cause else ""))


COLUMNS_ABI = "columns-v1"
#: The column file carries the surface section (the point forecast's planes: precipitation, sea-level pressure,
#: cloud, gust, CAPE and the rest, exact f32; rw-soundings surface.rs).
COLUMNS_SURFACE_ABI = "columns-surface-v1"
#: ``rw_soundings --series``: each fixed grid's point-forecast time series file (rw-store ``rw-store.series.v1``).
SERIES_ABI = "series-v1"
#: The file a grid's series is written to: ``<store>/<domain>/series.wser``.
SERIES_NAME = "series.wser"
_STAGES = re.compile(r"^COLUMNS-STAGES (\S+) (.*)$")


def write_columns(run, out, *, domain=None, threads=None, tile=16, every_minutes=0, exact=False, member=None,
                  as_domain=None, timeout=None):
    """The run's any-point column store (rw-store version 2, ``rw-store.columns.v2``): every column of every domain at each history time,
    one file per domain and time under ``out/<domain>/<YYYYMMDDTHHMMSSZ>.wcol``, chunked so one sounding anywhere is
    one small read. ``every_minutes`` keeps only valid times on that cadence (0 keeps every time). Returns the
    renderer's ``COLUMNS <path> bytes=<n> ms=<t>`` rows as dicts. ``exact`` stores every 3-D value's f32 instead of
    the quantized default. ``member`` and ``as_domain`` name the files' member and domain instead of the ones read
    off the path (an ensemble member's frame: ``out/members/<member>/<domain>/``). ``timeout`` (seconds) kills a
    writer that has not finished and raises, so a hung or stalled ``rw_soundings`` never holds its caller (the live
    store passes :func:`woof.live_columns.frame_timeout_seconds`)."""
    exe = binary()
    abi = subprocess.run([str(exe), "--abi"], capture_output=True, text=True, timeout=30).stdout
    if COLUMNS_ABI not in abi:
        raise RuntimeError(f"{exe} cannot write a column store (--abi: {abi.strip()!r}); rebuild rw-soundings")
    sources = inventory(Path(run), domain=domain)
    if every_minutes:
        def keep(row):
            m = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2})[_:](\d{2})[_:](\d{2})", Path(row["path"]).name)
            return m is None or (int(m[2]) * 60 + int(m[3])) % every_minutes == 0
        sources = [row for row in sources if keep(row)]
    if member is not None or as_domain is not None:
        sources = [{**row, **({"member": str(member)} if member is not None else {}),
                    **({"domain": str(as_domain)} if as_domain is not None else {})} for row in sources]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    request = {"sources": sources, "out": str(out.resolve()), "tile": tile, "exact": bool(exact),
               **({"threads": threads} if threads else {})}
    with tempfile.TemporaryDirectory(prefix="gpuwm-columns-") as temporary:
        path = Path(temporary) / "request.json"
        path.write_text(json.dumps(request), encoding="utf-8")
        try:
            result = subprocess.run([str(exe), "--columns", str(path)], capture_output=True, text=True,
                                    timeout=timeout)
        except subprocess.TimeoutExpired:  # subprocess.run has killed and reaped the writer
            raise RuntimeError(f"column store not written: rw_soundings --columns did not finish in {timeout:g} s; "
                               "it was stopped") from None
    if result.returncode:
        raise RuntimeError("column store not written: " + (_cause(result.stderr) or f"exit {result.returncode}"))
    # Each file's stage times (stderr COLUMNS-STAGES: grid_ms, encode_write_ms, surface_ms, ...), for the receipt.
    stages = {}
    for line in result.stderr.splitlines():
        m = _STAGES.match(line.strip())
        if m:
            values = {}
            for word in m[2].split():
                key, sep, value = word.partition("=")
                if sep and key.endswith("_ms"):
                    try:
                        values[key] = float(value)
                    except ValueError:
                        pass
            stages[m[1]] = values
    surface = COLUMNS_SURFACE_ABI in abi
    rows = []
    for line in result.stdout.splitlines():
        if line.startswith("COLUMNS "):
            path_text, *fields = line[len("COLUMNS "):].rsplit(" ", 2)
            row = {"path": path_text}
            row.update({k: float(v) for k, v in (f.split("=", 1) for f in fields)})
            row["surface"] = surface
            if "surface_ms" in stages.get(path_text, {}):
                row["surface_ms"] = stages[path_text]["surface_ms"]
            rows.append(row)
    return rows


def write_series(store, *, domains=None, threads=None, timeout=None) -> list[dict]:
    """Each fixed grid's point-forecast time series file under a column store (``<store>/<domain>/series.wser``,
    rw-store ``rw-store.series.v1``), from its hourly files' surface sections, the deterministic run and every member
    (``<store>/members/<member>/<domain>/``) in one file: a whole meteogram at a point, an ensemble's included, is
    then about three small reads. Input and output only, every value the hourly file's f32.

    Returns one row per grid: ``{"domain", "path", "bytes", "ms", "members", "times", "fields"}`` when written, or
    ``{"domain", "skipped": reason}`` (a moving grid is read from its hourly files; a store written before the surface
    section has nothing to fold). ``[]`` with a ``skipped`` row when the engine's rw_soundings predates ``series-v1``.
    ``timeout`` (seconds) kills a writer that has not finished and raises."""
    exe = binary()
    abi = subprocess.run([str(exe), "--abi"], capture_output=True, text=True, timeout=30).stdout
    if SERIES_ABI not in abi:
        return [{"domain": "*", "skipped": f"{exe} writes no series file (--abi: {abi.strip()!r})"}]
    argv = [str(exe), "--series", str(Path(store).resolve())]
    if threads:
        argv += ["--threads", str(int(threads))]
    argv += [str(d) for d in (domains or ())]
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"series not written: rw_soundings --series did not finish in {timeout:g} s; "
                           "it was stopped") from None
    if result.returncode:
        raise RuntimeError("series not written: " + (_cause(result.stderr) or f"exit {result.returncode}"))
    rows = []
    for line in result.stdout.splitlines():
        if line.startswith("SERIES "):
            path_text, *fields = line[len("SERIES "):].rsplit(" ", 5)
            row = {"path": path_text, "domain": Path(path_text).parent.name}
            for f in fields:
                key, _, value = f.partition("=")
                row[key] = float(value) if key == "ms" else int(value)
            rows.append(row)
        elif line.startswith("SERIES-SKIP "):
            domain, _, why = line[len("SERIES-SKIP "):].partition(" ")
            rows.append({"domain": domain, "skipped": why})
    return rows


def register_cli(sub):
    parser = sub.add_parser("soundings", help="Draw the website-style sounding window from a run folder")
    parser.add_argument("run", type=Path, help="single run, ensemble member folder, wrfout, or rw-store folder")
    parser.add_argument("--point", "--station", action="append",
                        help="LAT,LON, NAME=LAT,LON, an airport's ICAO or IATA code (KOUN, OUN), a sounding "
                             "site's WMO number (72357), or an ID in --stations; repeat for multiple points")
    parser.add_argument("--stations", type=Path, help='JSON station catalogue: {"ID": [lat, lon]}; its IDs come '
                        "before the built-in airports and sounding sites")
    parser.add_argument("--out", type=Path, help="render root (default RUN/render)")
    parser.add_argument("--domain", help="domain identifier to select; for a global run, the grid to draw from "
                        "(default: the finest one that covers each point)")
    parser.add_argument("--mode", action="append", help="mean, all (members + P10-P90), members (every member, one picture each), or a member directory ID; repeat. Exactly what is named is drawn (default mean and all, and members for an ensemble run)")
    parser.add_argument("--interval-minutes", type=int, default=60, help="profile cadence from first available valid time (default hourly)")
    parser.add_argument("--threads", type=int, default=None, help="CPU workers (default 4 for pictures, every core for --columns)")
    parser.add_argument("--setting", action="append", default=[], metavar="KEY=VALUE", help="website window setting, e.g. theme=light, parcel=ml, brand=..., init=2026-10-22T00:00Z (the lead's start)")
    parser.add_argument("--columns", type=Path, metavar="DIR",
                        help="write the run's any-point column store into DIR instead of pictures (no --point needed)")
    parser.add_argument("--every-minutes", type=int, default=0, help="with --columns: only valid times on this cadence")
    parser.add_argument("--series", type=Path, metavar="STORE",
                        help="fold a column store's hourly files into each fixed grid's point-forecast time series "
                             "file (STORE/<domain>/series.wser); the run argument is ignored")
    parser.set_defaults(func=cli_main)


def cli_main(args):
    if getattr(args, "series", None) is not None:
        for row in write_series(args.series, domains=[args.domain] if args.domain else None, threads=args.threads):
            if row.get("skipped"):
                print(f"Series {row['domain']}: not written ({row['skipped']})")
            else:
                print(f"Series {row['domain']}: {row['members']} member(s), {row['times']} times, {row['fields']} "
                      f"planes, {row['bytes'] / 1e6:.1f} MB -> {row['path']}")
        return 0
    if args.columns is not None:
        rows = write_columns(args.run, args.columns, domain=args.domain, threads=args.threads,
                             every_minutes=args.every_minutes)
        total = sum(r.get("bytes", 0) for r in rows)
        from woof.products_missing import drawn
        drawn(args.columns, soundings=True)
        print(f"Column store: {len(rows)} files, {total / 1e6:.1f} MB in {args.columns}")
        return 0
    if not args.point:
        raise ValueError("--point is required (or --columns DIR to write the column store)")
    stations = {} if args.stations is None else {k.upper(): v for k, v in json.loads(args.stations.read_text()).items()}
    if args.interval_minutes <= 0 or (args.threads is not None and args.threads <= 0):
        raise ValueError("interval-minutes and threads must be positive")
    settings = {}
    for value in args.setting:
        key, sep, val = value.partition("=")
        if not sep:
            raise ValueError("--setting takes KEY=VALUE")
        settings[key] = val
    manifest = render_run(args.run, points=[point(p, stations) for p in args.point],
                          out=args.out, modes=args.mode or None, domain=args.domain,
                          interval_minutes=args.interval_minutes, settings=settings, threads=args.threads or 4)
    for row in json.loads(manifest.read_text(encoding="utf-8")).get("not_drawn", ()):
        print(f"Not drawn: {row['point'] or 'every point'} on {row['domain']} at {len(row['times'])} time(s): {row['reason']}")
    print(f"Soundings: {manifest}")
    return 0


def member_listing(run):
    """List durable member IDs and lineage without opening weather arrays."""
    from woof.ensemble.lineage import member_display
    root = Path(run).resolve()
    if root.is_file():
        root = root.parent
    manifest = next((parent / "ensemble-run.json" for parent in (root, *root.parents)
                     if (parent / "ensemble-run.json").is_file()), None)
    if manifest is None:
        return []
    document = json.loads(manifest.read_text(encoding="utf-8"))
    records = document.get("lineage", {}).get("members") or document.get("request", {}).get("provenance", [])
    return [{"member": f"member-{row['member']:04d}",
             "label": member_display(row, f"member-{row['member']:04d}"),
             "family": row.get("parent_family", ""), "model_key": row.get("model_key", ""),
             "provenance": row} for row in records]


def lineage_viewer(output, listing):
    """Attach the member picker and lineage legend to the public sounding window."""
    import html
    output = Path(output)
    manifest_path = output / "soundings-manifest.json"
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {row["member"]: row for row in listing}
    pages = {}
    for picture in document.get("pictures", []):
        png = Path(picture["png"])
        if not png.is_absolute():
            png = output / png
        profile = png.with_suffix(".json")
        data = json.loads(profile.read_text(encoding="utf-8"))
        mode = data.get("mode", "mean")
        row = by_id.get(mode)
        label = row["label"] if row else mode
        data["member_listing"] = listing
        if row:
            data["provenance"] = row["provenance"]
        for member in data.get("members", []):
            if member["member"] in by_id:
                member.update(by_id[member["member"]])
        profile.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        picture.update(mode=mode, label=label)
        pages.setdefault(png.parent, []).append((png, data, label))
    for folder, pictures in pages.items():
        options = "".join(f'<option value="{html.escape(mode, quote=True)}">{html.escape(by_id.get(mode, {}).get("label", mode))}</option>'
                          for mode in dict.fromkeys(data.get("mode", "mean") for _, data, _ in pictures))
        figures = "".join(f'<figure data-member="{html.escape(data.get("mode", "mean"), quote=True)}"><figcaption>{html.escape(data["valid"])} {html.escape(label)} '
                          f'<a href="{html.escape(png.with_suffix(".json").name, quote=True)}">profile JSON</a></figcaption>'
                          f'<img loading="lazy" src="{html.escape(png.name, quote=True)}" alt="{html.escape(label, quote=True)}"></figure>'
                          for png, data, label in pictures)
        legend = "".join(f'<li>{html.escape(row["label"])}</li>' for row in listing)
        page = ('<!doctype html><meta charset="utf-8"><title>Ensemble soundings</title>'
                '<style>body{background:#101018;color:#eee;font:16px sans-serif}img{max-width:100%}a{color:#8cf}</style>'
                '<h1>Ensemble soundings</h1><label>Member <select id="member-picker">' + options + '</select></label>'
                '<details open><summary>Member legend</summary><ul>' + legend + '</ul></details>' + figures +
                '<script>const picker=document.getElementById("member-picker");function selectMember(){'
                'for(const figure of document.querySelectorAll("figure[data-member]"))figure.hidden=figure.dataset.member!==picker.value;}'
                'picker.addEventListener("change",selectMember);selectMember();</script>')
        (folder / "index.html").write_text(page, encoding="utf-8")
    document["member_listing"] = listing
    manifest_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
