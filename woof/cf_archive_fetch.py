"""Table-driven annual CF archive acquisition, with Rust-owned data binding.

Courtesy to the archive's server. THE BREAKAGE THIS PREVENTS (26 Nov 2026): NOAA PSL's THREDDS subset service, the
only public home of the 20CRv3 ensemble mean on its 1 degree grid, answers HTTP 429 (too many requests) for hours to a
client that asks it for many starts at once, several at a time from several machines, every ensemble member
downloading the same files again, and each refused file retried five times within 80 s; every 20CRv3 start then
fails. Now:
- one machine-wide download cache (``WOOF_CF_ARCHIVE_CACHE``; ``off`` disables it) keyed by the request URL, so
  ensemble members, reruns and other runs over the same box and window ask the service once;
- at most ``max_concurrent`` requests to one host at a time across every process of this account on the machine
  (lock files beside the fetch locks);
- a 429 or 503 starts a machine-wide cooldown for that host: the server's Retry-After when it sends one, otherwise
  the table's backoff in minutes; every process waits it out before asking again;
- once one file of an acquisition is refused for good, the rest are not asked;
- the final error names the service and what it answered.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request
from woof.nomads_governor import paced_urlopen as urlopen, retry_after_seconds

from woof import fetch_guard

TABLE = Path(__file__).with_name("authorities") / "native-cf-fetch.v1.json"
MANIFEST_SCHEMA = "gpuwm-native-cf-fetch-manifest-v1"
REQUEST_NAME = "native-cf-request.json"

#: A row's "courtesy" block overrides these per source. Backoff is in seconds and grows per refusal; the budget bounds
#: all waiting of one acquisition (WOOF_CF_ARCHIVE_WAIT_S overrides it, e.g. for a test or a patient sweep).
COURTESY_DEFAULTS = {"max_concurrent": 1, "backoff_seconds": [120, 300, 600], "wait_budget_seconds": 1200}
WAIT_ENV = "WOOF_CF_ARCHIVE_WAIT_S"
CACHE_ENV = "WOOF_CF_ARCHIVE_CACHE"
STATE_ENV = "WOOF_CF_ARCHIVE_STATE"
REFUSED = (429, 503)
TRANSIENT = (408, 500, 502, 504)


def _user_agent() -> str:
    try:
        from woof import __version__ as version
    except Exception:  # noqa: BLE001 - a name is enough
        version = "unknown"
    return f"woof/{version} (cf-archive-fetch)"


def courtesy(source: str) -> dict:
    """The source's request policy: the defaults with the row's own ``courtesy`` block over them."""
    policy = dict(COURTESY_DEFAULTS)
    policy.update(row(source).get("courtesy") or {})
    raw = os.environ.get(WAIT_ENV)
    if raw:
        policy["wait_budget_seconds"] = float(raw)
    return policy


def _state_root() -> Path:
    raw = os.environ.get(STATE_ENV)
    root = Path(raw).expanduser() if raw else Path(fetch_guard.lock_root())
    root.mkdir(parents=True, exist_ok=True)
    return root


def cache_root() -> Path | None:
    """The machine-wide download cache, or None when ``WOOF_CF_ARCHIVE_CACHE=off``."""
    raw = os.environ.get(CACHE_ENV)
    if raw is not None:
        return None if raw.strip().lower() in ("", "0", "off", "none") else Path(raw).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "woof" / "cf-archive"


class Abandoned(RuntimeError):
    """Another file of this acquisition was refused for good, so this one is not asked."""


class _OutOfTime(Exception):
    pass


# A refused file's retry goes before any new request of this process to the same host. The breakage it prevents
# (3.0.11 R5, tests/test_cf_archive_polite.py on a loaded node): with one slot per host, the refused file polled the
# slot once a second while the other worker took it again the moment each of its files ended, so the retry was
# starved and every remaining file of the acquisition was asked before the refusal was settled.
_RETRIES_LOCK = threading.Lock()
_RETRIES: dict[str, int] = {}


def _retries(host: str) -> int:
    with _RETRIES_LOCK:
        return _RETRIES.get(host, 0)


def _retry_pending(host: str, delta: int) -> None:
    with _RETRIES_LOCK:
        count = _RETRIES.get(host, 0) + delta
        if count > 0:
            _RETRIES[host] = count
        else:
            _RETRIES.pop(host, None)


def _cooldown_path(host: str) -> Path:
    return _state_root() / f"cf-host-{host}.cooldown.json"


def cooldown_left(host: str, clock=time.time) -> float:
    """Seconds until this machine may ask ``host`` again (0 when it may)."""
    document = _cached_document(_cooldown_path(host)) or {}
    try:
        return max(0.0, float(document.get("until", 0)) - clock())
    except (TypeError, ValueError):
        return 0.0


def mark_cooldown(host: str, seconds: float, status: int, clock=time.time) -> None:
    """Hold every process of this machine off ``host`` for ``seconds`` (never shortening a longer hold)."""
    until = max(clock() + seconds, clock() + cooldown_left(host, clock))
    try:
        _json(_cooldown_path(host), {"host": host, "until": until, "status": status, "pid": os.getpid(),
                                     "set": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    except OSError:
        pass  # this process still waits out its own backoff


class _HostTurn:
    """One of ``limit`` machine-wide request slots for ``host``, taken after any cooldown has passed."""

    def __init__(self, host: str, limit: int, deadline: float, stop: threading.Event | None,
                 clock=time.time, sleeper=time.sleep, retry: bool = False) -> None:
        self.host, self.limit, self.deadline, self.stop = host, max(1, int(limit)), deadline, stop
        self.clock, self.sleeper, self.stream, self.retry = clock, sleeper, None, retry

    def _pause(self, seconds: float) -> None:
        end = self.clock() + seconds
        while (left := end - self.clock()) > 0:
            if self.stop is not None and self.stop.is_set():
                raise Abandoned("another file of this acquisition was refused")
            self.sleeper(min(left, 2.0))

    def __enter__(self) -> "_HostTurn":
        while True:
            if self.stop is not None and self.stop.is_set():
                raise Abandoned("another file of this acquisition was refused")
            wait = cooldown_left(self.host, self.clock)
            if wait > 0:
                if self.clock() + wait > self.deadline:
                    raise _OutOfTime()
                self._pause(wait)
                continue
            if not self.retry and _retries(self.host) > 0:
                # A refused file of this process is waiting to ask again: it goes first (see _RETRIES).
                if self.clock() > self.deadline:
                    raise _OutOfTime()
                self._pause(0.1)
                continue
            for index in range(self.limit):
                stream = (_state_root() / f"cf-host-{self.host}.slot{index}.lock").open("a+b")
                try:
                    taken = fetch_guard._try_lock(stream)
                except OSError:
                    stream.close()
                    raise
                if taken:
                    self.stream = stream
                    return self
                stream.close()
            if self.clock() > self.deadline:
                raise _OutOfTime()
            self._pause(0.1 if self.retry else 1.0)

    def __exit__(self, *exc) -> None:
        if self.stream is not None:
            fetch_guard._unlock(self.stream)
            self.stream.close()
            self.stream = None


def sources() -> tuple[str, ...]:
    return tuple(json.loads(TABLE.read_text(encoding="utf-8"))["sources"])


def contract(source: str) -> str | None:
    return row(source).get("contract") if source in sources() else None


def row(source: str) -> dict:
    document = json.loads(TABLE.read_text(encoding="utf-8"))
    if document["schema"] != "gpuwm-native-cf-fetch-v1":
        raise ValueError("Unsupported native CF fetch table schema")
    return document["sources"][source]


def validate_window(source: str, cycle: datetime, hours: int,
                    cadence: int | None = None) -> tuple[datetime, ...]:
    metadata = row(source)
    spacing = metadata["cadence_hours"] if cadence is None else cadence
    native = metadata["cadence_hours"]
    if cycle.hour % native or cycle.minute or cycle.second or cycle.microsecond:
        raise ValueError(f"{source} publishes {native}-hourly analyses; choose 00/03/06/09/12/15/18/21 UTC")
    if type(spacing) is not int or spacing < native or spacing % native:
        raise ValueError(f"{source} cadence must be a positive multiple of its {native} h analysis clock")
    if type(hours) is not int or hours < 0 or hours % spacing:
        raise ValueError(f"--hours must be a nonnegative multiple of the {spacing} h cadence")
    times = tuple(cycle + timedelta(hours=i) for i in range(0, hours + 1, spacing))
    first = datetime.fromisoformat(metadata["coverage_start"])
    last = datetime.fromisoformat(metadata["coverage_end"])
    if times[0] < first or times[-1] > last:
        raise ValueError(f"{source} coverage is {first:%Y-%m-%d %H} UTC to {last:%Y-%m-%d %H} UTC; the requested boundary window leaves it")
    return times


def subset_longitudes(area, resolution: float) -> tuple[float, float]:
    """The box's west and east edges as the THREDDS subset service must be asked them.

    The archive's longitudes run 0 to 360 on a grid of whole multiples of ``resolution``.
    - A box that crosses neither 180 E nor 0 E is asked exactly as given (west -110, east -75 stays so).
    - A box across the antimeridian is given as west 170.17, east -169.97. The service refuses west > east
      (HTTP 400, "Bounding Box must have west <= east"), so it is asked in the archive's own longitudes,
      170.17 to 190.03, and the columns come back in order across 180 E.
    - A box that reaches 0 E from the west reaches the archive's seam after its last column at 359. The
      service joins the columns across that seam but labels them from the requested west edge, not from
      the grid (west -10.5 returns the column at 350 labelled 349.5; east 0 or 360 does the same), and
      even a west edge on the grid comes back labelled past 360 (349 to 371), which the geographic reader
      refuses. Such a box, and a box of a whole turn, is asked as the whole ring of its latitude band,
      0 to 360 - ``resolution``, which the service labels truly and the reader pairs across 0 E.
    """
    west, east = float(area.lon_west), float(area.lon_east)
    if west < east < 360.0 and not west < 0.0 <= east:
        return area.lon_west, area.lon_east
    west %= 360.0
    east %= 360.0
    if east <= west:
        east += 360.0
    if east >= 360.0:
        return 0.0, 360.0 - resolution
    return round(west, 6), round(east, 6)


def plans(source: str, times: tuple[datetime, ...], area) -> list[dict]:
    metadata = row(source)
    west, east = subset_longitudes(area, float(metadata["resolution_degrees"]))
    result = []
    for year in sorted({value.year for value in times}):
        suffix = next(era["suffix"] for era in metadata["eras"] if year <= era["through_year"])
        selected = [value for value in times if value.year == year]
        for field in metadata["files"]:
            directory = field["directory"] + suffix
            query = urlencode({
                "var": field["variable"], "north": area.lat_north,
                "south": area.lat_south, "west": west, "east": east,
                "horizStride": 1, "time_start": selected[0].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "time_end": selected[-1].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "timeStride": (int((times[1]-times[0]).total_seconds()/3600) // metadata["cadence_hours"]
                               if len(times) > 1 else 1), "accept": "netcdf"})
            name = f"{field['stem']}.{year}.nc"
            result.append(dict(field, name=name, year=year, primary=True,
                valid_times=[value.isoformat() for value in selected],
                url=f"{metadata['ncss_root']}/{directory}/{name}?{query}"))
    for role, field in metadata["invariants"].items():
        result.append(dict(field, role=role, name=f"published-{role}.nc", primary=False,
                           url=f"{metadata['file_root']}/{field['path']}"))
    return result


def latest_cycle(source: str, hours: int, cadence: int | None = None) -> datetime:
    cycle = datetime.fromisoformat(row(source)["coverage_end"]) - timedelta(hours=hours)
    validate_window(source,cycle,hours,cadence)
    return cycle


def request_identity(source: str, times: tuple[datetime, ...], area) -> dict:
    return {"schema": "gpuwm-native-cf-request-v1", "source": source,
            "valid_times": [value.isoformat() for value in times], "area": area.as_manifest(),
            "table_sha256": sha256(TABLE), "urls": [item["url"] for item in plans(source,times,area)]}


def check_prior_request(out: Path, *, source: str, cycle: datetime,
                        hours: int, cadence: int | None, area) -> None:
    expected = request_identity(source,validate_window(source,cycle,hours,cadence),area)
    if _cached_document(Path(out) / REQUEST_NAME) != expected:
        raise ValueError("The native CF cache belongs to another acquisition request")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, document) -> None:
    fetch_guard.atomic_write_text(path, json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _cached_document(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _refusal(url: str, service: str, error, refusals: int, waited: float, budget: float) -> str:
    code = getattr(error, "code", None)
    if code in REFUSED:
        told = retry_after_seconds(error)
        why = (f"HTTP {code} {'Too Many Requests' if code == 429 else 'Service Unavailable'} {refusals} times; "
               f"this machine waited {waited / 60:.0f} min between asks (budget {budget / 60:.0f} min), "
               + (f"the service asked for {told:.0f} s more" if told else "the service gave no Retry-After")
               + ". The service is limiting how often it is asked; the request itself is sound. Try again later")
    else:
        why = f"{error}"
    return f"CF archive acquisition failed after bounded retries: {service} refused it: {why}: {url}: {error}"


def _download(url: str, destination: Path, policy: dict | None = None, *, deadline: float | None = None,
              stop: threading.Event | None = None, clock=time.time, sleeper=time.sleep) -> None:
    policy = dict(COURTESY_DEFAULTS, **(policy or {}))
    host = urlsplit(url).hostname or "archive"
    service = policy.get("service") or f"the archive server {host}"
    budget = float(policy["wait_budget_seconds"])
    started = clock()
    deadline = started + budget if deadline is None else deadline
    backoff = [float(value) for value in policy["backoff_seconds"]] or [120.0]
    temporary = destination.with_suffix(destination.suffix + ".part")
    last, refusals, transient = None, 0, 0
    retrying = False  # True while this file, once refused, holds its place ahead of new requests (_RETRIES)
    try:
        while True:
            try:
                with _HostTurn(host, policy["max_concurrent"], deadline, stop, clock, sleeper, retry=retrying):
                    request = Request(url, headers={"User-Agent": _user_agent()})
                    with urlopen(request, timeout=180) as response, temporary.open("wb") as stream:
                        while block := response.read(1024 * 1024):
                            stream.write(block)
                temporary.replace(destination)
                return
            except _OutOfTime:
                break
            except Abandoned:
                if temporary.exists():
                    fetch_guard.quarantine(temporary, tag="incomplete")
                raise
            except HTTPError as error:
                last = error
                error.close()
                if error.code in REFUSED:
                    wait = retry_after_seconds(error) or backoff[min(refusals, len(backoff) - 1)]
                    refusals += 1
                    mark_cooldown(host, wait, error.code, clock)
                    if refusals > len(backoff) or clock() + wait > deadline:
                        break
                    print(f"fetch: {service} answered HTTP {error.code}; this machine asks it again in "
                          f"{wait / 60:.1f} min", file=sys.stderr)
                    if not retrying:
                        _retry_pending(host, 1)
                        retrying = True
                    continue  # the next turn waits out the cooldown, with every other process of this machine
                if error.code not in TRANSIENT:
                    break
                transient += 1
            except (URLError, TimeoutError, ConnectionError) as error:
                last = error
                transient += 1
            if transient >= 4 or clock() + 30 * transient > deadline:
                break
            sleeper(30 * transient)
        if temporary.exists():
            fetch_guard.quarantine(temporary, tag="incomplete")
        if stop is not None:
            stop.set()  # refused for good: the rest of this acquisition is not asked, set before the place is freed
        raise RuntimeError(_refusal(url, service, last if last is not None else "no answer within the wait budget",
                                    refusals, clock() - started, budget))
    finally:
        if retrying:
            _retry_pending(host, -1)


def _cache_entry(url: str) -> tuple[Path, Path] | None:
    root = cache_root()
    if root is None:
        return None
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:40]
    return root / f"{key}.nc", root / f"{key}.json"


def _copy_in(source: Path, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def _fetch(url: str, destination: Path, policy: dict, *, deadline: float | None = None,
           stop: threading.Event | None = None) -> bool:
    """``url``'s bytes at ``destination``, from the machine-wide cache when they are there. True when cached."""
    entry = _cache_entry(url)
    if entry is None:
        _download(url, destination, policy, deadline=deadline, stop=stop)
        return False
    data, stamp = entry
    # One process downloads a URL; the others (ensemble members, a second sweep) wait for it and copy.
    wait = float(policy.get("wait_budget_seconds", COURTESY_DEFAULTS["wait_budget_seconds"])) + 900
    with fetch_guard.hold("cf-archive-cache", data, timeout_s=wait,
                          progress=lambda message: print(message, file=sys.stderr)):
        cached = _cached_document(stamp)
        if (data.is_file() and cached is not None and cached.get("url") == url
                and cached.get("sha256") == sha256(data)):
            _copy_in(data, destination)
            return True
        if stop is not None and stop.is_set():
            raise Abandoned("another file of this acquisition was refused")
        _download(url, data, policy, deadline=deadline, stop=stop)
        _json(stamp, {"url": url, "sha256": sha256(data), "bytes": data.stat().st_size,
                      "fetched": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
        _copy_in(data, destination)
        return False


def _forget(url: str) -> None:
    """Drop ``url`` from the cache (its bytes failed validation)."""
    entry = _cache_entry(url)
    for path in entry or ():
        try:
            path.unlink()
        except OSError:
            pass


def transfer_all(items: list, transfer, workers: int) -> list:
    """``transfer`` over ``items`` with ``workers`` threads; after the first failure no further item is started, and
    that first failure is what is raised. ``transfer(item, stop)`` gets the shared stop event."""
    stop = threading.Event()
    failures: list[BaseException] = []
    guard = threading.Lock()

    def one(item):
        if stop.is_set():
            return None
        try:
            return transfer(item, stop)
        except BaseException as error:  # noqa: BLE001 - re-raised below, the first one
            with guard:
                if not failures and not isinstance(error, Abandoned):
                    failures.append(error)
            stop.set()
            if isinstance(error, Abandoned):
                return None
            raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, item) for item in items]
    for future in futures:
        if future.exception() is not None and not failures:
            failures.append(future.exception())
    if failures:
        raise failures[0]
    return [future.result() for future in futures]


def _validate(path: Path, item: dict, metadata: dict) -> None:
    from woof.netcdf_bridge import open_dataset
    with open_dataset(path) as dataset:
        if item["variable"] not in dataset.variables:
            raise ValueError(f"{path.name}: expected variable {item['variable']!r} is absent")
        variable = dataset.variables[item["variable"]]
        if getattr(variable, "statistic", None) != metadata["statistic"]:
            raise ValueError(f"{path.name}: expected {metadata['statistic']}; a member or another statistic cannot initialize this route")
        if item["primary"]:
            actual = [value.isoformat() for value in dataset.variables["time"].times()]
            if actual != item["valid_times"]:
                raise ValueError(f"{path.name}: the provider returned times {actual}, expected {item['valid_times']}")


def acquire(*, source: str, cycle: datetime, hours: int, cadence: int | None,
            area, out: Path, workers: int = 2, force: bool = False) -> dict:
    from woof import fetch_routes
    from woof.netcdf_bridge import resolve_netcdf_bin, _run
    metadata = row(source)
    times = validate_window(source, cycle, hours, cadence)
    if area is None:
        raise ValueError("A native CF subset needs --area or --point with --radius-km so it does not download variable-year global archives")
    if type(workers) is not int or workers <= 0:
        raise ValueError("--fetch-workers must be a positive whole number")
    binary = resolve_netcdf_bin()
    abi = _run([str(binary), "--abi"], what="CF invariant binding capability").stdout
    if "bind_published_invariants_v1" not in abi:
        raise RuntimeError("The installed rw_netcdf lacks published invariant binding; install the matching engine bridges before fetching this source")
    items = plans(source, times, area)
    identity = request_identity(source,times,area)
    out = Path(out).resolve()
    with fetch_guard.hold("native-cf", out):
        out.mkdir(parents=True, exist_ok=True)
        request_path = out / REQUEST_NAME
        old = _cached_document(request_path)
        # Preserve completed or partial earlier requests, then recover without a filesystem decision.
        if force or (old is not None and old != identity):
            owned = [REQUEST_NAME, "fetch-manifest.json", "SHA256SUMS", "inputs.txt",
                     "prep-command.txt", "prep-arguments.json", "invariant.nc", "invariant.provenance.json"]
            if old is not None:
                old_manifest = out / "fetch-manifest.json"
                if old_manifest.is_file():
                    owned += [entry["path"] for entry in json.loads(old_manifest.read_text())["files"]]
                owned += [path.name for path in out.glob("*.fetch.json")]
                for url in old["urls"]:
                    # Primary filenames are the annual key's last component, before its query.
                    owned.append(url.split("?", 1)[0].rsplit("/", 1)[-1])
                owned += ["published-height.nc", "published-land.nc"]
            for name in dict.fromkeys(owned):
                path = out / name
                if path.is_file():
                    fetch_guard.quarantine(path, tag="previous-request")
        _json(request_path, identity)

        policy = courtesy(source)
        deadline = time.time() + float(policy["wait_budget_seconds"])

        def transfer(item, stop):
            destination = out / item["name"]
            stamp = destination.with_suffix(".nc.fetch.json")
            cached = _cached_document(stamp)
            reusable = (destination.is_file() and cached is not None
                        and cached.get("url") == item["url"] and cached.get("sha256") == sha256(destination))
            if not reusable:
                if destination.exists():
                    fetch_guard.quarantine(destination, tag="unverified")
                _fetch(item["url"], destination, policy, deadline=deadline, stop=stop)
            try:
                _validate(destination, item, metadata)
            except ValueError:
                fetch_guard.quarantine(destination, tag="invalid-cf")
                _forget(item["url"])
                raise
            entry = {"path": item["name"], "bytes": destination.stat().st_size,
                     "sha256": sha256(destination), "url": item["url"], "variable": item["variable"],
                     "primary": item["primary"], "reused": reusable}
            _json(stamp, entry)
            print(f"fetch {source}: {item['name']} ({entry['bytes']} bytes)", file=sys.stderr)
            return entry

        started = time.monotonic()
        files = transfer_all(items, transfer, workers)
        supplement = out / "invariant.nc"
        receipt_path = out / "invariant.provenance.json"
        time_files = [out / item["name"] for item in items if item["primary"] and item["stem"] == "hgt"]
        receipt = _cached_document(receipt_path)
        reusable = (supplement.is_file() and receipt is not None
                    and receipt.get("supplement_sha256") == sha256(supplement))
        if not reusable:
            if supplement.exists():
                fetch_guard.quarantine(supplement, tag="unverified")
            if receipt_path.exists():
                fetch_guard.quarantine(receipt_path, tag="unverified")
            completed = _run([str(binary), "bind-invariants", str(out / "published-height.nc"),
                metadata["invariants"]["height"]["variable"], str(out / "published-land.nc"),
                metadata["invariants"]["land"]["variable"], str(supplement), *map(str, time_files)],
                what="published invariant binding")
            receipt = json.loads(completed.stdout)
            receipt["sources"] = [entry for entry in files if not entry["primary"]]
            receipt["supplement_sha256"] = sha256(supplement)
            _json(receipt_path, receipt)
        files.append({"path": supplement.name, "bytes": supplement.stat().st_size,
                      "sha256": sha256(supplement), "primary": True, "role": "published_invariant_binding"})
        inputs = out / fetch_routes.INPUT_LIST_NAME
        fetch_guard.atomic_write_text(inputs, "".join(str(out / entry["path"]) + "\n" for entry in files if entry["primary"]))
        fetch_guard.atomic_write_text(out / fetch_routes.SHA256SUMS_NAME,
            "".join(entry["sha256"] + "  " + entry["path"] + "\n" for entry in files))
        tokens = ["--source", source, "--input-list", str(inputs), "--supplement", str(supplement),
                  "--author-input-manifest", str(out / "inputs.json")]
        fetch_routes.write_prep_arguments(out, source=source, prep_source=source, cycle=cycle, tokens=tokens)
        fetch_guard.atomic_write_text(out / fetch_routes.PREP_COMMAND_NAME, fetch_routes.render_prep_command(tokens) + "\n")
        manifest = {"schema": MANIFEST_SCHEMA, "source": source, "contract": metadata["contract"],
                    "statistic": metadata["statistic"], "resolution_degrees": metadata["resolution_degrees"],
                    "request": identity, "files": files, "valid_times": identity["valid_times"],
                    "surface_policy": metadata["surface_policy"], "invariant_binding": receipt,
                    "total_bytes": sum(entry["bytes"] for entry in files),
                    "wall_seconds": time.monotonic() - started, "workers": workers}
        _json(out / fetch_routes.MANIFEST_NAME, manifest)
        return manifest


def cli(args) -> int:
    from woof.fetch import _resolve_area, parse_cycle
    source = args.source
    unsupported = ["member", "validate", "transport", "engine", "mode", "cache_dir",
                   "p_top_pa", "forecast_start_hour", "bridge", "wps_namelist", "experiment_config",
                   "static_input", "static_receipt", "manifest_out"]
    supplied = ["--" + key.replace("_", "-") for key in unsupported if getattr(args, key, None) is not None]
    # --accept-inventory-change is on by default since 3.0.11 (woof.fetch) and speaks to a provider
    # inventory a CF subset does not have, so it is not counted as a request this route cannot serve.
    supplied += ["--" + key.replace("_", "-") for key in ("retrieve", "all_levels", "author_front_door_manifest") if getattr(args, key, False)]
    if supplied:
        raise ValueError(f"{', '.join(supplied)} does not describe annual CF subset acquisition; use --cycle, --hours, --cadence and --area")
    if args.cycle is None or args.hours is None or args.out is None:
        raise ValueError("fetch requires --cycle, --hours and --out")
    if args.cycle == "latest":
        cycle = latest_cycle(source,args.hours,args.cadence)
    else:
        cycle = parse_cycle(args.cycle, source)
    manifest = acquire(source=source, cycle=cycle, hours=args.hours, cadence=args.cadence,
                       area=_resolve_area(args), out=args.out,
                       workers=args.fetch_workers or 2, force=args.force_refetch)
    print(json.dumps(manifest, sort_keys=True, allow_nan=False))
    return 0
