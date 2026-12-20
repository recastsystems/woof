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

The subset service's OPeNDAP twin. THE BREAKAGE THIS PREVENTS (17 Dec 2026, from about 00:10Z): PSL's subset service
stopped answering most requests (read timeouts after minutes) while its catalog and OPeNDAP endpoint answered, and
every 20CRv3 start failed with "CF archive acquisition failed after bounded retries ... The read operation timed out".
Now a request that the subset service or the file server fails (a timeout, a dropped connection, HTTP 5xx, or the wait
budget running out while it is slow) is asked of the same server's OPeNDAP endpoint: the same variable, times, levels
and box, chosen by index as the subset service chooses them, written as a classic NetCDF file with the subset
service's variables, values and attributes (see :func:`_twin_download`). An HTTP 429 is not handed over: it speaks for
the whole server. Both endpoints share the host's one turn and its cooldown, so one request at a time per machine still
holds; once a service has failed, this machine asks the twin first for ``SUBSET_DOWN_SECONDS``.

The mirror, a third route that does not depend on PSL. THE BREAKAGE THIS PREVENTS (17 Dec 2026):
PSL's subset and OPeNDAP services both read-timed-out on cold 1925 files (prsSI/shum.1925.nc) while a 2015 request
answered in 0.2 s; a rented machine lost its first attempt after 38 min of fetching, and a second machine's repro of the same start
took 52 min. A row may name a mirror table (``mirror``, in the authorities folder). When the subset service and its
OPeNDAP twin both fail a file the mirror holds, the fetch reads the mirror's own grid (NCAR RDA ds131.3 for 20CRv3:
the same analysis on its T254 Gaussian grid, by HTTP byte range, no login) and remakes the provider's selection with
the provider's own interpolation and attributes (see :func:`_mirror_download`); the mirror table states the measured
round-off. A file the mirror cannot remake is refused by name. While the twin is asked for a file the mirror holds,
its first failure hands over at once (no 15 min of retries), and once it has failed this machine goes straight to the
mirror for ``SUBSET_DOWN_SECONDS``.

The mirror's relay. THE BREAKAGE THIS PREVENTS (17 Dec 2026, a 20CRv3 start of 2015-12-31T15 on a rented card):
with PSL down the start went to NCAR, which served 10 of the 11 files and failed
anl_mean_2015_HGT_pres.nc on every try on both hosts ("NetCDF: HDF error", "Unknown file format"), so the start failed
on all three routes after 802 s. netCDF-C's byte-range reader gives each HTTP request a fixed 100 s and asks for every
piece of HDF5 metadata separately; NCAR's data.gdex host at times sends nothing for over 100 s (a home machine, the same file
and box: "Operation timed out after 100001 milliseconds with 0 bytes received"), and its thredds host answers 429. One
such answer failed the whole read, and the next try began again from nothing. Now netCDF-C reads through a relay on
127.0.0.1 in the reading process: it asks NCAR for each chunk's bytes as netCDF-C asks them and for the metadata in
whole blocks (``block_bytes``, 1 MiB), one request at a time over one kept-alive connection per host, gives
each answer the read timeout (``WOOF_CF_ARCHIVE_READ_S``), asks a failed block again of the next root (``range_tries``)
and rests a root that answers 429 or 503, and keeps every block it got, so a read netCDF-C gave up on is read again
from where it stopped.

NCAR's fill value. THE BREAKAGE THIS PREVENTS (17 Dec 2026, the same cell read through the relay and compared with PSL's
own answers): NCAR's NetCDF gives every variable cfgrib's ``_FillValue`` 9999, and netCDF4 read a 250 hPa height of
exactly 9999 m as missing, so the budget interpolation left that point out: 4 points of PSL's grid at 15Z and 13 at
21Z were off by up to 8.3 m, in pairs of opposite sign across the point. 20CRv3 has no missing point in the fields the
mirror remakes, so the mirror reads every value as a value.

The shared store. THE BREAKAGE THIS PREVENTS (same day): each order fetched its slices from PSL again on its own box,
so a slow file cost card time on every box. With ``WOOF_CF_ARCHIVE_STORE=s3://bucket/prefix/`` set (boto3 and the
machine's own role), every answer this machine's cache holds is also kept there under the same key, and a file is
read from there before any upstream is asked; a preparation machine can fetch with long waits
(``WOOF_CF_ARCHIVE_WAIT_S``, and ``WOOF_CF_ARCHIVE_READ_S`` for one request's read) before a box boots.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
import hashlib
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit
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
#: Seconds a request may wait for the server's next bytes before it counts as timed out (WOOF_CF_ARCHIVE_READ_S).
READ_TIMEOUT_S = 180
READ_ENV = "WOOF_CF_ARCHIVE_READ_S"
STORE_ENV = "WOOF_CF_ARCHIVE_STORE"
#: The cache key suffix of a file the mirror remade (kept apart from the provider's own bytes and the twin's).
MIRROR_SUFFIX = "#mirror"
#: After a subset or file service fails on this machine, its OPeNDAP twin is asked first for this long.
SUBSET_DOWN_SECONDS = 1800
#: The cache key suffix of a file the OPeNDAP twin wrote (kept apart from the subset service's own bytes).
TWIN_SUFFIX = "#opendap"
_THREDDS_SERVICES = ("/thredds/ncss/grid/", "/thredds/ncss/", "/thredds/fileServer/")


def _read_timeout() -> float:
    raw = os.environ.get(READ_ENV)
    if not raw:
        return READ_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{READ_ENV} must be a number of seconds, not {raw!r}") from None
    if not value > 0:
        raise ValueError(f"{READ_ENV} must be a positive number of seconds, not {raw!r}")
    return value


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


class _SubsetFailed(Exception):
    """The subset or file service failed this request in a way its OPeNDAP twin may not (see the module notes)."""


_DOWN = "marked down"  # _SubsetFailed's argument when the service was not asked: another file found it failing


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
                    raise _OutOfTime("cooldown")  # the server asked for the wait: never handed to the twin
                self._pause(wait)
                continue
            if not self.retry and _retries(self.host) > 0:
                # A refused file of this process is waiting to ask again: it goes first (see _RETRIES).
                if self.clock() > self.deadline:
                    raise _OutOfTime("cooldown")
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
                    if cooldown_left(self.host, self.clock) > 0 or (not self.retry and _retries(self.host) > 0):
                        # The turn's last holder was refused between the checks above and this take.
                        fetch_guard._unlock(stream)
                        stream.close()
                        break
                    self.stream = stream
                    return self
                stream.close()
            if self.clock() > self.deadline:
                raise _OutOfTime("turn")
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


def _hands_over(error: BaseException) -> bool:
    """A failure that is the service's own, which its OPeNDAP twin may not share (see _download's ``twin``)."""
    if isinstance(error, HTTPError):
        return error.code in TRANSIENT or error.code == 503
    return isinstance(error, (URLError, TimeoutError, ConnectionError, HTTPException))


def _download(url: str, destination: Path, policy: dict | None = None, *, deadline: float | None = None,
              stop: threading.Event | None = None, clock=time.time, sleeper=time.sleep, twin: bool = False) -> None:
    """``url`` at ``destination``, politely (module notes). With ``twin``, a failure that is the service's own (a
    timeout, a dropped connection, HTTP 5xx, the budget running out while it is slow) raises :class:`_SubsetFailed`
    at once, for the caller to ask the OPeNDAP twin; a 429 and a request the service calls wrong (4xx) do not."""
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
    handover = False  # the failure is the service's own and the caller asks the OPeNDAP twin next (twin=True)
    try:
        while True:
            try:
                with _HostTurn(host, policy["max_concurrent"], deadline, stop, clock, sleeper, retry=retrying):
                    if twin and service_down_left(url, clock) > 0:
                        # Another file of this machine found the service failing while this one waited its turn.
                        raise _SubsetFailed(_DOWN)
                    request = Request(url, headers={"User-Agent": _user_agent()})
                    try:
                        with urlopen(request, timeout=_read_timeout()) as response, temporary.open("wb") as stream:
                            while block := response.read(1024 * 1024):
                                stream.write(block)
                    except Exception as error:
                        if twin and _hands_over(error):
                            mark_service_down(url, f"{service}: {error}", clock)  # before the turn is freed
                        if isinstance(error, HTTPError) and error.code in REFUSED:
                            # Also before the turn is freed: the hold, and this file's place ahead of new requests.
                            # Set after it, a slow write of the hold let the other worker ask for file after file.
                            wait = retry_after_seconds(error) or backoff[min(refusals, len(backoff) - 1)]
                            refusals += 1
                            if not retrying and not (twin and error.code == 503):
                                _retry_pending(host, 1)
                                retrying = True
                            mark_cooldown(host, wait, error.code, clock)
                        raise
                temporary.replace(destination)
                return
            except _OutOfTime as late:
                handover = twin and late.args[:1] != ("cooldown",)
                break
            except Abandoned:
                if temporary.exists():
                    fetch_guard.quarantine(temporary, tag="incomplete")
                raise
            except HTTPError as error:
                last = error
                error.close()
                if error.code in REFUSED:
                    if twin and error.code == 503:
                        handover = True  # the twin waits out the same cooldown before it asks
                        break
                    if refusals > len(backoff) or clock() + wait > deadline:
                        break
                    print(f"fetch: {service} answered HTTP {error.code}; this machine asks it again in "
                          f"{wait / 60:.1f} min", file=sys.stderr)
                    continue  # the next turn waits out the cooldown, with every other process of this machine
                if error.code not in TRANSIENT:
                    break
                transient += 1
                if twin:
                    handover = True
                    break
            except (URLError, TimeoutError, ConnectionError, HTTPException) as error:
                last = error
                transient += 1
                if twin:
                    handover = True
                    break
            if transient >= 4 or clock() + 30 * transient > deadline:
                break
            sleeper(30 * transient)
        if temporary.exists():
            fetch_guard.quarantine(temporary, tag="incomplete")
        message = _refusal(url, service, last if last is not None else "no answer within the wait budget",
                           refusals, clock() - started, budget)
        if handover:
            raise _SubsetFailed(message)
        if stop is not None:
            stop.set()  # refused for good: the rest of this acquisition is not asked, set before the place is freed
        raise RuntimeError(message)
    finally:
        if retrying:
            _retry_pending(host, -1)


# --------------------------------------------------------------------------- the OPeNDAP twin (module notes)

def opendap_twin(url: str) -> tuple[str, dict | None] | None:
    """The OPeNDAP dataset beside a THREDDS subset (``ncss``) or file (``fileServer``) URL, with the subset's query
    (None for a whole file); None for any other URL."""
    parts = urlsplit(url)
    for service in _THREDDS_SERVICES:
        head, found, tail = parts.path.partition(service)
        if found and tail:
            dataset = urlunsplit((parts.scheme, parts.netloc, f"{head}/thredds/dodsC/{tail}", "", ""))
            return dataset, (dict(parse_qsl(parts.query)) if "/ncss/" in service else None)
    return None


def _service_of(url: str) -> str:
    path = urlsplit(url).path
    if "/thredds/fileServer/" in path:
        return "fileServer"
    return "dodsC" if "/thredds/dodsC/" in path else "ncss"


def _down_path(host: str, service: str) -> Path:
    return _state_root() / f"cf-host-{host}.{service}-down.json"


def service_down_left(url: str, clock=time.time) -> float:
    """Seconds this machine still asks ``url``'s OPeNDAP twin first, because its service failed here lately."""
    document = _cached_document(_down_path(urlsplit(url).hostname or "archive", _service_of(url))) or {}
    try:
        return max(0.0, float(document.get("until", 0)) - clock())
    except (TypeError, ValueError):
        return 0.0


def mark_service_down(url: str, why: str, clock=time.time) -> None:
    host = urlsplit(url).hostname or "archive"
    try:
        _json(_down_path(host, _service_of(url)), {
            "host": host, "service": _service_of(url), "until": clock() + SUBSET_DOWN_SECONDS, "why": why[:600],
            "pid": os.getpid(), "set": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    except OSError:
        pass  # this acquisition still asks the twin; the next one tries the service once more


_DDS_TOKEN = re.compile(r"[{}\[\]=;:]|[^\s{}\[\]=;:]+")
_DAS_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|[{};,]|[^\s{};,"]+', re.S)
#: DAP2 base type -> (XDR wire dtype, classic NetCDF dtype). XDR widens 16-bit integers to 32 bits; bytes are opaque.
_DAP_TYPES = {"Byte": ("u1", "i1"), "Int16": (">i4", "i2"), "UInt16": (">u4", "i2"), "Int32": (">i4", "i4"),
              "UInt32": (">u4", "i4"), "Float32": (">f4", "f4"), "Float64": (">f8", "f8")}
#: DAS attribute type -> classic NetCDF dtype (None: text).
_DAS_TYPES = {"String": None, "Url": None, "Byte": "i1", "Int16": "i2", "UInt16": "i4", "Int32": "i4",
              "UInt32": "f8", "Float32": "f4", "Float64": "f8"}
_UNIT_SECONDS = {"second": 1, "seconds": 1, "sec": 1, "secs": 1, "s": 1, "minute": 60, "minutes": 60, "min": 60,
                 "mins": 60, "hour": 3600, "hours": 3600, "hr": 3600, "hrs": 3600, "h": 3600, "day": 86400,
                 "days": 86400, "d": 86400}
_ORIGIN = re.compile(r"\s*(-?\d+)-(\d+)-(\d+)(?:[ T](\d+):(\d+)(?::(\d+(?:\.\d*)?))?)?\s*(?:Z|UTC|GMT|[+-]0+:?0*)?\s*$")
#: Coordinate values read from a twin, by (host, name, its dimensions, its attributes): ensemble members and the
#: other files of an acquisition share them. Every data answer's own map vectors are checked against them before use,
#: and a mismatch asks the coordinates again.
_COORDINATES: dict[tuple, object] = {}
_COORDINATES_LOCK = threading.Lock()


def _parse_dds(text: str) -> list[dict]:
    """A DAP2 DDS's top-level variables, in order: ``{"name", "type", "dims": [(dim, size)]}`` or, for a Grid,
    ``{"name", "grid": True, "array": {...}, "maps": [{...}]}``. Structures and sequences are refused."""
    tokens, position = _DDS_TOKEN.findall(text), 0

    def take(expected: str | None = None) -> str:
        nonlocal position
        if position >= len(tokens):
            raise ValueError("OPeNDAP DDS ends early")
        token = tokens[position]
        position += 1
        if expected is not None and token != expected:
            raise ValueError(f"OPeNDAP DDS: expected {expected!r}, found {token!r}")
        return token

    def declaration() -> dict:
        kind = take()
        if kind == "Grid":
            take("{"), take("ARRAY"), take(":")
            array = declaration()
            take("MAPS"), take(":")
            maps = []
            while tokens[position] != "}":
                maps.append(declaration())
            take("}")
            name = take()
            take(";")
            return {"name": name, "grid": True, "array": array, "maps": maps}
        if kind not in _DAP_TYPES:
            raise ValueError(f"OPeNDAP DDS: a {kind} is not read by this fetch")
        name, dims = take(), []
        while tokens[position] == "[":
            take("[")
            first = take()
            if tokens[position] == "=":
                take("=")
                dims.append((first, int(take())))
            else:
                dims.append((None, int(first)))
            take("]")
        take(";")
        return {"name": name, "type": kind, "dims": dims}

    take("Dataset"), take("{")
    found = []
    while tokens[position] != "}":
        found.append(declaration())
    return found


def _parse_das(text: str) -> dict[str, list]:
    """A DAP2 DAS: container name -> ``[(type, attribute, [raw values])]`` in the server's order."""
    tokens, position = _DAS_TOKEN.findall(text), 0

    def take(expected: str | None = None) -> str:
        nonlocal position
        if position >= len(tokens):
            raise ValueError("OPeNDAP DAS ends early")
        token = tokens[position]
        position += 1
        if expected is not None and token != expected:
            raise ValueError(f"OPeNDAP DAS: expected {expected!r}, found {token!r}")
        return token

    def container() -> list:
        attributes = []
        while tokens[position] != "}":
            first = take()
            if tokens[position] == "{":
                take("{")
                attributes.append(("Container", first, container()))
                take("}")
                continue
            name, values = take(), [take()]
            while tokens[position] == ",":
                take(",")
                values.append(take())
            take(";")
            attributes.append((first, name, values))
        return attributes

    take("Attributes"), take("{")
    found = {}
    while tokens[position] != "}":
        name = take()
        take("{")
        found[name] = container()
        take("}")
    return found


def _attribute(kind: str, raw: list):
    """A DAS attribute's value as the classic file stores it (text, or a 1-D array of its type)."""
    import numpy as np
    if kind not in _DAS_TYPES:
        raise ValueError(f"OPeNDAP DAS attribute type {kind} is not written by this fetch")
    if _DAS_TYPES[kind] is None:
        return ", ".join(re.sub(r"\\(.)", r"\1", value[1:-1], flags=re.S) if value.startswith('"') else value
                         for value in raw)
    dtype = np.dtype(_DAS_TYPES[kind])
    numbers = [float(value) if dtype.kind == "f" else int(value) for value in raw]
    return np.asarray(numbers, dtype=dtype)


def _written_attributes(entries: list) -> list[tuple[str, object]]:
    """A container's attributes as the subset service writes them: the server's own bookkeeping (``_ChunkSizes`` and
    the other names that start with ``_``, except ``_FillValue``) and nested containers left out."""
    return [(name, _attribute(kind, raw)) for kind, name, raw in entries
            if kind != "Container" and (not name.startswith("_") or name == "_FillValue")]


def _decode_dods(body: bytes) -> tuple[list[dict], dict]:
    """A DAP2 data answer: its DDS, and every array it carries by name (a Grid's maps as ``(grid, map)``)."""
    import numpy as np
    for marker in (b"\nData:\n", b"\nData:\r\n"):
        split = body.find(marker)
        if split >= 0:
            break
    else:
        raise ValueError("OPeNDAP answer has no data section: " + body[:200].decode("utf-8", "replace"))
    declarations = _parse_dds(body[:split].decode("utf-8", "replace"))
    position, arrays = split + len(marker), {}

    def read(entry: dict):
        nonlocal position
        wire, written = _DAP_TYPES[entry["type"]]
        shape = tuple(size for _, size in entry["dims"])
        count = math.prod(shape)
        if shape:
            lengths = np.frombuffer(body, ">u4", 2, position)
            if int(lengths[0]) != count or int(lengths[1]) != count:
                raise ValueError(f"OPeNDAP answer: {entry['name']} carries {lengths.tolist()} values, not {count}")
            position += 8
        if entry["type"] == "Byte":
            values = np.frombuffer(body, "u1", count, position).view("i1")
            position += count + (-count % 4)
        else:
            values = np.frombuffer(body, wire, count, position)
            position += values.nbytes
            values = values.astype(written) if entry["type"] in ("Int16", "Int32", "Float32", "Float64") \
                else values.astype(written.replace("i", "u")).view(written)
        return values.reshape(shape)

    for entry in declarations:
        if entry.get("grid"):
            arrays[entry["name"]] = read(entry["array"])
            for vector in entry["maps"]:
                arrays[(entry["name"], vector["name"])] = read(vector)
        else:
            arrays[entry["name"]] = read(entry)
    if position != len(body):
        raise ValueError(f"OPeNDAP answer has {len(body) - position} bytes past its last array")
    return declarations, arrays


def _time_offset(units: str, moment: datetime) -> float:
    """``moment`` in a CF time axis's ``units`` (``hours since 1800-1-1 00:00:0.0``), on the standard calendar."""
    word, since, origin = units.strip().partition(" since ")
    match = _ORIGIN.match(origin)
    if not since or word.strip().lower() not in _UNIT_SECONDS or match is None:
        raise ValueError(f"OPeNDAP time units {units!r} are not read by this fetch")
    year, month, day, hour, minute, second = match.groups()
    base = datetime(int(year), int(month), int(day), int(hour or 0), int(minute or 0)) + timedelta(
        seconds=float(second or 0))
    return (moment - base).total_seconds() / _UNIT_SECONDS[word.strip().lower()]


def _edge_index(values, target: float) -> int:
    """The index the subset service takes for a box edge: the grid point nearest it, a tie to the higher index (as
    netCDF-Java rounds on a regular axis), held inside the axis."""
    import numpy as np
    values = np.asarray(values, dtype="f8")
    if len(values) == 1:
        return 0
    step = (values[-1] - values[0]) / (len(values) - 1)
    if step and np.all(np.abs(np.diff(values) - step) <= abs(step) * 1e-6):
        index = math.floor((target - values[0]) / step + 0.5)
    else:
        index = int(np.argmin(np.abs(values - target)))
    return min(max(index, 0), len(values) - 1)


def _selection(axis: str, values, query: dict, attributes: list) -> tuple[int, int, int]:
    """(first, stride, last) of one dimension, inclusive, as the subset service selects it for ``query``."""
    import numpy as np
    count = len(values)
    if axis == "T":
        units = next((str(value) for name, value in attributes if name == "units"), "")
        moments = [datetime.fromisoformat(query[key].replace("Z", "+00:00")).replace(tzinfo=None)
                   for key in ("time_start", "time_end")]
        start, end = (_time_offset(units, moment) for moment in moments)
        inside = np.nonzero((np.asarray(values, "f8") >= start - 1e-6) & (np.asarray(values, "f8") <= end + 1e-6))[0]
        if not len(inside):
            raise ValueError(f"OPeNDAP twin: no time between {query['time_start']} and {query['time_end']}")
        return int(inside[0]), int(query.get("timeStride") or 1), int(inside[-1])
    if axis in ("X", "Y"):
        low, high = ((float(query["west"]), float(query["east"])) if axis == "X"
                     else (float(query["south"]), float(query["north"])))
        if axis == "X" and float(np.min(values)) >= 0.0:
            low, high = (value + 360.0 if value < 0.0 else value for value in (low, high))
        if low > high:
            raise ValueError(f"OPeNDAP twin: the box's {'west' if axis == 'X' else 'south'} edge {low} is past its "
                             f"{'east' if axis == 'X' else 'north'} edge {high}")
        if axis == "X" and len(values) > 1:
            cell = abs(float(values[-1]) - float(values[0])) / (len(values) - 1)
            if low < float(np.min(values)) - cell or high > float(np.max(values)) + cell:
                # subset_longitudes asks such a box as the whole ring; a box past the seam is never cut short here
                raise ValueError(f"OPeNDAP twin: the box {low} to {high} runs past the grid's longitude seam")
        first, last = sorted((_edge_index(values, low), _edge_index(values, high)))
        return first, int(query.get("horizStride") or 1), last
    return 0, 1, count - 1


def _missing_as_nan(values, attributes: list):
    """A float variable as the subset service writes it: netCDF-Java reads it enhanced, so a value equal to its
    ``missing_value`` or ``_FillValue``, or outside its ``valid_range`` (``valid_min``, ``valid_max``), is written
    as NaN. (PSL's answers of 30 Nov 2026: the 36 lake points of the 2015 tsoil and soilw boxes over Missouri are NaN
    from the subset service and -9.96921e36 through OPeNDAP.)"""
    import numpy as np
    if values.dtype.kind != "f":
        return values
    own = dict(attributes)
    bad = np.zeros(values.shape, dtype=bool)
    for key in ("missing_value", "_FillValue"):
        for marker in np.atleast_1d(own.get(key, [])):
            bad |= values == np.asarray(marker).astype(values.dtype)
    bounds = np.atleast_1d(own["valid_range"]) if "valid_range" in own else None
    low = bounds[0] if bounds is not None and len(bounds) == 2 else np.atleast_1d(own["valid_min"])[0] \
        if "valid_min" in own else None
    high = bounds[1] if bounds is not None and len(bounds) == 2 else np.atleast_1d(own["valid_max"])[0] \
        if "valid_max" in own else None
    with np.errstate(invalid="ignore"):
        if low is not None:
            bad |= values < np.asarray(low).astype(values.dtype)
        if high is not None:
            bad |= values > np.asarray(high).astype(values.dtype)
    return np.where(bad, np.asarray(np.nan, dtype=values.dtype), values) if bad.any() else values


def _axis(name: str, attributes: list) -> str:
    named = next((str(value).upper() for key, value in attributes if key == "axis"), "")
    if named in ("X", "Y", "Z", "T"):
        return named
    return {"time": "T", "lat": "Y", "latitude": "Y", "lon": "X", "longitude": "X"}.get(name.lower(), "")


def _twin_download(url: str, variable: str, destination: Path, policy: dict, *,
                   stop: threading.Event | None = None, clock=time.time, hand_over: bool = False) -> dict:
    """What ``url`` asks for, read from its OPeNDAP twin and written at ``destination``; returns the twin's receipt.

    A subset (``ncss``) URL: its variable at the times, levels and box the subset service would select (each edge to
    the grid point nearest it, every level, the times from time_start to time_end at timeStride), written as the
    subset service writes a classic file: the variable and its coordinate variables with the dataset's own values and
    attributes (the server's ``_`` bookkeeping left out), ``coordinates`` on the variable and a ``calendar`` on a time
    axis that has none (as the subset service adds them), the dataset's global attributes, a ``History`` naming this
    route, and the box's geospatial bounds. A file (``fileServer``) URL: the variable and its coordinates, whole, with
    their attributes. Requests: the DDS, the DAS, the coordinates (once per acquisition and coordinate) and the data,
    each through :func:`_download`, so the host's one turn, its cooldown and the wait budget hold. With
    ``hand_over`` (a mirror holds the file), a failure that is the service's own raises :class:`_SubsetFailed` at
    once instead of being retried."""
    import numpy as np
    from woof.io.nc_writer_bridge import ClassicSchema
    dataset, query = opendap_twin(url)
    host = urlsplit(dataset).hostname or "archive"
    twin_policy = dict(policy, service=f"the OPeNDAP service of {host}")
    deadline = clock() + float(twin_policy["wait_budget_seconds"])
    asked: list[str] = []

    def get(suffix: str) -> bytes:
        piece = destination.with_name(f".{destination.name}.twin{len(asked)}")
        asked.append(dataset + suffix)
        _download(dataset + suffix, piece, twin_policy, deadline=deadline, stop=stop, twin=hand_over)
        try:
            return piece.read_bytes()
        finally:
            piece.unlink(missing_ok=True)

    declarations = {entry["name"]: entry for entry in _parse_dds(get(".dds").decode("utf-8", "replace"))}
    attributes = {name: _written_attributes(entries)
                  for name, entries in _parse_das(get(".das").decode("utf-8", "replace")).items()}
    found = declarations.get(variable)
    if found is None:
        raise ValueError(f"OPeNDAP twin {dataset} has no variable {variable!r}")
    array = found["array"] if found.get("grid") else found
    dims = [name for name, _ in array["dims"]]
    coordinates = [name for name in dims if name in declarations and not declarations[name].get("grid")]
    keys = {name: (host, name, tuple(declarations[name]["dims"]),
                   json.dumps([(key, value.tolist() if hasattr(value, "tolist") else value)
                               for key, value in attributes.get(name, [])], sort_keys=True))
            for name in coordinates}

    def known(fresh: bool) -> dict:
        with _COORDINATES_LOCK:
            have = {} if fresh else {name: _COORDINATES[keys[name]] for name in coordinates if keys[name] in _COORDINATES}
        missing = [name for name in coordinates if name not in have]
        if missing:
            _, arrays = _decode_dods(get(".dods?" + ",".join(missing)))
            with _COORDINATES_LOCK:
                for name in missing:
                    have[name] = _COORDINATES[keys[name]] = arrays[name]
        return have

    for fresh in (False, True):
        values = known(fresh)
        picks = []
        for name, size in array["dims"]:
            if query is None or name not in values:
                picks.append((0, 1, size - 1))
            else:
                picks.append(_selection(_axis(name, attributes.get(name, [])), values[name], query,
                                        attributes.get(name, [])))
        constraint = variable + "".join(f"[{first}:{stride}:{last}]" for first, stride, last in picks)
        if not found.get("grid"):  # a plain array carries no map vectors: its coordinates are asked beside it
            constraint += "".join(f",{name}[{first}:{stride}:{last}]" for (name, _), (first, stride, last)
                                  in zip(array["dims"], picks) if name in values)
        _, arrays = _decode_dods(get(".dods?" + quote(constraint, safe=":,")))
        data = arrays[variable]
        expected = {name: values[name][first:last + 1:stride] for (name, _), (first, stride, last)
                    in zip(array["dims"], picks) if name in values}
        received = {name: arrays.get((variable, name), arrays.get(name)) for name in expected}
        if all(vector is not None and vector.shape == expected[name].shape
               and vector.tobytes() == np.ascontiguousarray(expected[name]).tobytes()
               for name, vector in received.items()):
            break
        if fresh:
            raise ValueError(f"OPeNDAP twin {dataset}: the answer's coordinates are not the ones its axes select")
    shape = tuple(len(range(first, last + 1, stride)) for first, stride, last in picks)
    if data.shape != shape:
        raise ValueError(f"OPeNDAP twin {dataset}: {variable} came back {data.shape}, asked {shape}")

    schema = ClassicSchema("cdf1" if data.nbytes < 1 << 30 else "cdf2")
    dimids = {name: schema.def_dim(name, size) for name, size in zip(dims, shape)}
    written = []
    for name in coordinates:
        vector = received[name]
        varid = schema.def_var(name, vector.dtype, (dimids[name],))
        own = attributes.get(name, [])
        for key, value in own:
            schema.put_var_attr(varid, key, value)
        if query is not None and _axis(name, own) == "T" and not any(key == "calendar" for key, _ in own):
            schema.put_var_attr(varid, "calendar", "gregorian")
        written.append((varid, vector))
    varid = schema.def_var(variable, data.dtype, tuple(dimids[name] for name in dims))
    for key, value in attributes.get(variable, []):
        schema.put_var_attr(varid, key, value)
    if query is not None:
        schema.put_var_attr(varid, "coordinates", "".join(f"{name} " for name in dims))
        data = _missing_as_nan(data, attributes.get(variable, []))
    written.append((varid, data))
    for key, value in attributes.get("NC_GLOBAL", []):
        schema.put_global_attr(key, value)
    if query is not None:
        schema.put_global_attr("History", f"Read through the OPeNDAP service by woof cf-archive-fetch after the subset "
                                          f"service failed this request\nOriginal Dataset = {dataset.rsplit('/', 1)[-1]}")
        for name, size in zip(dims, shape):
            axis, vector = _axis(name, attributes.get(name, [])), received.get(name)
            if axis not in ("X", "Y") or vector is None or not len(vector):
                continue
            step = abs(float(vector[-1]) - float(vector[0])) / (len(vector) - 1) if len(vector) > 1 else 0.0
            low, high = float(np.min(vector)) - step / 2, float(np.max(vector)) + step / 2
            if axis == "X":
                if step and len(vector) * step >= 360.0 - 1e-9:
                    low, high = -180.0, 180.0
                else:
                    shift = 360.0 * round((float(query["west"]) - low) / 360.0)
                    low, high = low + shift, high + shift
            schema.put_global_attr(f"geospatial_{'lon' if axis == 'X' else 'lat'}_min", low, dtype="f8")
            schema.put_global_attr(f"geospatial_{'lon' if axis == 'X' else 'lat'}_max", high, dtype="f8")
    temporary = destination.with_suffix(destination.suffix + ".part")
    with schema.create(temporary) as writer:
        for varid, values in written:
            writer.write_var(varid, np.ascontiguousarray(values))
    temporary.replace(destination)
    return {"served_by": "opendap", "dataset": dataset, "constraint": constraint, "requests": len(asked)}

# --------------------------------------------------------------------------- the mirror (module notes)

_MIRROR_READER = r"""
import http.client, http.server, json, os, sys, threading, time, urllib.error, urllib.parse, urllib.request
import numpy as np
spec = json.loads(sys.argv[1])
# netCDF-C reads through this process's own relay on 127.0.0.1, never through a proxy
os.environ["no_proxy"] = os.environ["NO_PROXY"] = ",".join(
    [part for part in (os.environ.get("no_proxy") or os.environ.get("NO_PROXY") or "").split(",") if part]
    + ["127.0.0.1", "localhost"])
import netCDF4

BLOCK, urls, folder, wait = int(spec["block"]), list(spec["urls"]), spec["blocks"], float(spec["timeout"])
EXACT = min(BLOCK, 1 << 16)
deadline = float(spec["deadline"])
os.makedirs(folder, exist_ok=True)
state = {"size": None, "busy": 0, "requests": 0, "bytes": 0, "again": 0, "seconds": 0.0, "slowest": 0.0}
count, upstream = threading.Lock(), threading.Lock()
rest = {}


connections = {}


def answer(url, method, headers):
    # (status, headers, body) of one request: one kept-alive connection per host (urllib, which follows the
    # environment's proxy, when a proxy serves the host); the body only of a 206 or a HEAD
    parts = urllib.parse.urlsplit(url)
    if urllib.request.getproxies().get(parts.scheme) and not urllib.request.proxy_bypass(parts.hostname or ""):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers, method=method),
                                        timeout=wait) as got:
                return got.status, got.headers, got.read() if got.status == 206 else b""
        except urllib.error.HTTPError as error:
            return error.code, error.headers, b""
    key = (parts.scheme, parts.netloc)
    for fresh in (key not in connections, True):
        if fresh:
            old = connections.pop(key, None)
            if old is not None:
                old.close()
            kind = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
            connections[key] = kind(parts.netloc, timeout=wait)
        connection = connections[key]
        try:
            connection.request(method, parts.path + (f"?{parts.query}" if parts.query else ""), headers=headers)
            got = connection.getresponse()
            whole = got.status == 206 or method == "HEAD"  # any other body is left unread: the connection goes
            body = got.read() if whole else b""
        except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
            connections.pop(key, None).close()
            if fresh:
                raise
            continue  # a kept-alive connection the host had closed: once more on a new one
        except Exception:
            connections.pop(key, None).close()
            raise
        if got.will_close or not whole:
            connections.pop(key, None).close()
        return got.status, got.headers, body


def ask(first=None, last=None):
    # One answer from the mirror's roots: the file's length (HEAD) or bytes first..last, each read given ``wait``
    # seconds; a root that answers 429 or 503 rests for its Retry-After, a failed ask goes to the next root.
    errors = []
    for attempt in range(int(spec["range_tries"])):
        url = urls[attempt % len(urls)]
        if rest.get(url, 0.0) > time.time():
            url = min(urls, key=lambda u: rest.get(u, 0.0))
        pause = rest.get(url, 0.0) - time.time()
        if pause > 0:
            if time.time() + pause > deadline:
                break
            time.sleep(pause)
        headers = {"User-Agent": spec["agent"]}
        if first is not None:
            headers["Range"] = f"bytes={first}-{last}"
        state["requests"] += 1
        began = time.time()
        try:
            status, said, body = answer(url, "GET" if first is not None else "HEAD", headers)
            took = time.time() - began
            state["seconds"] += took
            state["slowest"] = max(state["slowest"], took)
            got = said.get("Content-Range") or ""
            if first is None and status == 200:
                return int(said["Content-Length"])
            if first is not None and status == 206 and got.startswith(f"bytes {first}-{last}/"):
                if len(body) != last - first + 1:
                    raise OSError(f"sent {len(body)} of bytes {first}-{last}")
                state["bytes"] += len(body)
                return body
            if status in (429, 503):
                after = (said.get("Retry-After") or "").strip()
                rest[url] = time.time() + (min(float(after), 300.0) if after.isdigit() else 30.0)
            errors.append(f"{url}: HTTP {status}" + (f" {got!r}, not bytes {first}-{last}" if first is not None else ""))
        except Exception as error:  # noqa: BLE001 - each failed ask is said and asked again
            errors.append(f"{url}: {type(error).__name__}: {error}")
        state["again"] += 1
        print(f"relay: {errors[-1]}; asking again", file=sys.stderr, flush=True)
        if time.time() + 2.0 * (attempt + 1) > deadline:
            break
        time.sleep(2.0 * (attempt + 1))
    raise OSError("; ".join(errors[-2:]) or "no time left")


def size():
    if state["size"] is None:
        state["size"] = ask()
    return state["size"]


def read(first, last):
    # bytes first..last: a chunk's bytes (EXACT or more) asked as netCDF-C asks them and kept under their range;
    # smaller reads (the file's metadata) from whole blocks; all kept by this child (or an earlier one for this
    # file), the mirror asked only for what is missing, one request at a time
    if last - first + 1 >= EXACT:
        path = os.path.join(folder, f"{first}-{last}")
        with upstream:
            if not os.path.exists(path):
                body = ask(first, last)
                with open(path + ".part", "wb") as out:
                    out.write(body)
                os.replace(path + ".part", path)
        with open(path, "rb") as stream:
            return stream.read()
    low, high = first // BLOCK, last // BLOCK
    with upstream:
        missing = [b for b in range(low, high + 1) if not os.path.exists(os.path.join(folder, str(b)))]
        while missing:
            run = [missing.pop(0)]
            while missing and missing[0] == run[-1] + 1 and len(run) < 8:
                run.append(missing.pop(0))
            body = ask(run[0] * BLOCK, min((run[-1] + 1) * BLOCK, size()) - 1)
            for index, b in enumerate(run):
                path = os.path.join(folder, str(b))
                with open(path + ".part", "wb") as out:
                    out.write(body[index * BLOCK:(index + 1) * BLOCK])
                os.replace(path + ".part", path)
    pieces = []
    for b in range(low, high + 1):
        with open(os.path.join(folder, str(b)), "rb") as stream:
            pieces.append(stream.read())
    return b"".join(pieces)[first - low * BLOCK:last - low * BLOCK + 1]


class Relay(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True  # netCDF-C asks hundreds of small reads: no 40 ms wait on each

    def log_message(self, *args):
        pass

    def _answer(self, ranged):
        with count:
            state["busy"] += 1
        try:
            try:
                total = size()
                if ranged:
                    first, _, last = self.headers["Range"].split("=", 1)[1].partition("-")
                    first, last = int(first), min(int(last) if last else total - 1, total - 1)
                    body = read(first, last)
            except Exception:  # noqa: BLE001 - netCDF-C sees a failed read; the caller asks the file again
                self.send_response(502)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206 if ranged else 200)
            if ranged:
                self.send_header("Content-Range", f"bytes {first}-{last}/{total}")
            self.send_header("Content-Length", str(len(body) if ranged else total))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            if ranged:
                self.wfile.write(body)
        except OSError:
            pass  # netCDF-C gave up on this answer (its own 100 s); what was fetched stays in the blocks
        finally:
            with count:
                state["busy"] -= 1

    def do_HEAD(self):
        self._answer(False)

    def do_GET(self):
        if "Range" in self.headers:
            self._answer(True)
            return
        self.send_response(400)  # the relay answers byte ranges only, never a whole file
        self.send_header("Content-Length", "0")
        self.end_headers()


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Relay)
server.daemon_threads = True
threading.Thread(target=server.serve_forever, daemon=True).start()
local = f"http://127.0.0.1:{server.server_address[1]}/{urls[0].rsplit('/', 1)[-1]}#mode=bytes"


def box():
    data = netCDF4.Dataset(local)
    try:
        variable = data.variables[spec["variable"]]
        # NCAR's NetCDF gives every variable cfgrib's _FillValue 9999 although 20CRv3 has no missing point: a 250 hPa
        # height of exactly 9999 m is a value, not a gap (module notes)
        variable.set_auto_mask(False)
        dims = list(variable.dimensions)
        if dims[0] != "time" or dims[-2:] != ["latitude", "longitude"]:
            raise SystemExit(f"{spec['variable']} has dimensions {dims}, not time, [level,] latitude, longitude")
        units = data.variables["time"].units
        if not units.startswith("hours since 1800-01-01"):
            raise SystemExit(f"its time is in {units!r}, not hours since 1800-01-01")
        times = np.asarray(data.variables["time"][:], dtype="f8")
        wanted = np.asarray(spec["times"], dtype="f8")
        at = [int(np.flatnonzero(np.abs(times - value) < 1e-6)[0]) if (np.abs(times - value) < 1e-6).any() else -1
              for value in wanted]
        if min(at) < 0:
            raise SystemExit(f"it has no analysis at hours {[float(v) for v, i in zip(wanted, at) if i < 0]} since 1800")
        lat = np.asarray(data.variables["latitude"][:], dtype="f8")
        lon = np.asarray(data.variables["longitude"][:], dtype="f8")
        south, north = spec["lat"]
        rows = np.flatnonzero((lat >= south) & (lat <= north))
        west, east = spec["lon"]
        if east - west >= 360.0 - 1e-9:
            columns = np.arange(len(lon))
        else:
            west, east = west % 360.0, east % 360.0
            inside = (lon >= west) & (lon <= east) if west <= east else (lon >= west) | (lon <= east)
            columns = np.flatnonzero(inside)
            if west > east:
                columns = np.arange(len(lon))  # across the seam: the whole ring, cut in the caller
        first, last = min(at), max(at)
        block = variable[(slice(first, last + 1),) + (slice(None),) * (len(dims) - 3)
                         + (slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1))]
        block = np.ma.filled(np.ma.asarray(block, dtype="f4"), np.nan)[[i - first for i in at]]
        levels = np.asarray(data.variables[dims[1]][:], dtype="f8") if len(dims) == 4 else np.zeros(0)
        return block, lat[rows[0]:rows[-1] + 1], lon[columns[0]:columns[-1] + 1], levels, len(columns) == len(lon)
    finally:
        try:
            data.close()
        except Exception:  # noqa: BLE001
            pass


rounds, held = 0, -1
while True:
    rounds += 1
    try:
        block, lat, lon, levels, ring = box()
        break
    except Exception as error:  # noqa: BLE001 - a read netCDF-C gave up on: wait for the relay, then read again
        while state["busy"] and time.time() < deadline:
            time.sleep(0.5)
        now = len([name for name in os.listdir(folder) if not name.endswith(".part")])
        if now <= held or time.time() >= deadline:
            raise SystemExit(f"{type(error).__name__}: {error} (read {rounds} times; {state['again']} asks of the "
                             "mirror repeated)")
        held = now
        print(f"relay: read {rounds} stopped ({error}); reading again from the {now} blocks held", file=sys.stderr,
              flush=True)
np.savez(spec["out"], values=block, lat=lat, lon=lon, levels=levels, ring=np.asarray(ring))
print(json.dumps({"shape": list(block.shape), "levels": levels.tolist(), "reads": rounds,
                  "requests": state["requests"], "bytes": state["bytes"], "asked_again": state["again"],
                  "asking_seconds": round(state["seconds"], 1), "slowest_ask_seconds": round(state["slowest"], 1)}))
"""


def _mirror_table(name: str) -> dict:
    document = json.loads((TABLE.with_name(name)).read_text(encoding="utf-8"))
    if document.get("schema") != "gpuwm-cf-archive-mirror-v1":
        raise ValueError(f"{name}: unsupported mirror table schema {document.get('schema')!r}")
    return document


def mirror_plan(url: str) -> dict | None:
    """What a mirror would remake for ``url``: the row's mirror table, the field (or invariant) it maps the URL to,
    and the request's era, year and query; None when no row's mirror covers the URL. A field the mirror cannot remake
    comes back with its ``refused`` reason."""
    parts = urlsplit(url)
    base = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    document = json.loads(TABLE.read_text(encoding="utf-8"))
    for source, metadata in document["sources"].items():
        if not metadata.get("mirror"):
            continue
        for root, kind in ((metadata.get("ncss_root"), "subset"), (metadata.get("file_root"), "file")):
            root = (root or "").rstrip("/") + "/"
            if root == "/" or not base.startswith(root):
                continue
            table = _mirror_table(metadata["mirror"])
            tail = base[len(root):]
            if kind == "file":
                field = table.get("invariants", {}).get(tail)
                return None if field is None else {"table": table, "source": source, "kind": "invariant",
                                                    "field": field, "path": tail}
            directory, _, filename = tail.rpartition("/")
            era = next((era["suffix"] for era in metadata["eras"] if directory.endswith(era["suffix"])), None)
            if era is None or not filename.endswith(".nc") or "." not in filename[:-3]:
                return None
            stem, year = filename[:-3].rsplit(".", 1)
            key = f"{directory[:-len(era)]}/{stem}"
            field = table["fields"].get(key)
            if field is None or not year.isdigit():
                return None
            return {"table": table, "source": source, "kind": "subset", "field": field, "key": key, "stem": stem,
                    "year": int(year), "era": era, "query": dict(parse_qsl(parts.query)),
                    "resolution": float(metadata["resolution_degrees"])}
    return None


def _mirror_attributes(entries: list, era: str | None, overrides: dict | None = None,
                       year_range=None) -> list[tuple[str, object]]:
    import numpy as np
    out = []
    for key, value, kind in entries:
        if overrides and key in overrides:
            value = overrides[key]
        if value == "@year_range":
            value = year_range
        if kind == "text":
            out.append((key, value.replace("{era}", era) if era else value))
        else:
            out.append((key, np.asarray(value, dtype=kind)))
    return out


def _budget_weights(targets, axis, offsets, spacing: float, *, ring: bool):
    """(len(targets), len(axis)): each target's bilinear weights summed over its sub-points (target + offset x
    spacing). On a ring (whole circle of longitudes) the last point neighbours the first; off a ring a sub-point past
    the outermost point takes that point's value."""
    import numpy as np
    axis = np.asarray(axis, dtype="f8")
    weights = np.zeros((len(targets), len(axis)))
    for row, target in enumerate(targets):
        for offset in offsets:
            x = float(target) + float(offset) * spacing
            if ring:
                x %= 360.0
                right = int(np.searchsorted(axis, x, side="right"))
                left = (right - 1) % len(axis)
                right %= len(axis)
                gap = (axis[right] - axis[left]) % 360.0
                fraction = ((x - axis[left]) % 360.0) / gap if gap else 0.0
            elif x <= axis[0] or x >= axis[-1]:
                # past the outermost row read: only poleward of a grid's last row (the read reaches 1.5 degrees past
                # every sub-point otherwise), where that row's value stands
                left = right = 0 if x <= axis[0] else len(axis) - 1
                fraction = 0.0
            else:
                right = int(np.searchsorted(axis, x, side="right"))
                left = right - 1
                fraction = (x - axis[left]) / (axis[right] - axis[left])
            weights[row, left] += 1.0 - fraction
            weights[row, right] += fraction
    return weights


def _budget(values, lat, lon, ring: bool, target_lat, target_lon, interpolation: dict, spacing: float):
    """NCEP's budget interpolation (the mirror table's ``interpolation``) of ``values`` [..., lat, lon] (NaN where
    the input has no value) onto the target points: float64, NaN where less than ``minimum_weight`` of the full
    weight has a value."""
    import numpy as np
    order = np.argsort(lat)
    lat, values = np.asarray(lat, "f8")[order], np.asarray(values)[..., order, :]
    offsets = interpolation["subpoints"]
    wy = _budget_weights(target_lat, lat, offsets, spacing, ring=False)
    wx = _budget_weights(target_lon, lon, offsets, spacing, ring=ring)
    valid = ~np.isnan(values)
    total = np.einsum("ya,...ab,xb->...yx", wy, np.where(valid, values, 0.0).astype("f8"), wx)
    weight = np.einsum("ya,...ab,xb->...yx", wy, valid.astype("f8"), wx)
    full = float(len(offsets)) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(weight >= float(interpolation["minimum_weight"]) * full - 1e-9, total / weight, np.nan)


def _mirror_read(table: dict, file: str, spec: dict, destination: Path, policy: dict, *,
                 stop: threading.Event | None, deadline: float, clock=time.time, sleeper=time.sleep) -> dict:
    """One box of a mirror file, read in a child process by netCDF4 (``#mode=bytes``) through the child's own relay
    on 127.0.0.1 (module notes): the relay asks the mirror's roots for a chunk's bytes as netCDF-C asks them and for
    the file's metadata in whole blocks, over one kept-alive connection per host, gives each answer the read
    timeout (not netCDF-C's fixed 100 s), rests a root that answers 429 or 503 and asks the next, and keeps every
    block it got, so a read netCDF-C gave up on is read again from where it stopped. A child that still fails is
    tried again with the next root first, from the blocks already held."""
    import numpy as np
    errors = []
    roots = table["roots"]
    tries = int(table.get("tries", 4))
    blocks = destination.with_name(f".{destination.name}.mirror-blocks")
    try:
        for attempt in range(tries):
            if stop is not None and stop.is_set():
                raise Abandoned("another file of this acquisition was refused")
            order = roots[attempt % len(roots):] + roots[:attempt % len(roots)]
            urls = [f"{root.rstrip('/')}/{file}" for root in order]
            host = urlsplit(urls[0]).hostname or "mirror"
            left = deadline - clock()
            if left <= 0:
                break
            piece = destination.with_name(f".{destination.name}.mirror{attempt}.npz")
            try:
                with _HostTurn(host, int(table.get("max_concurrent", 1)), deadline, stop, clock, sleeper):
                    left = deadline - clock()
                    child = dict(spec, urls=urls, out=str(piece.resolve()), blocks=str(blocks.resolve()),
                                 timeout=_read_timeout(), agent=_user_agent(), deadline=time.time() + left - 10,
                                 block=int(table.get("block_bytes", 1 << 20)),
                                 range_tries=int(table.get("range_tries", 6)))
                    try:
                        done = subprocess.run([sys.executable, "-c", _MIRROR_READER, json.dumps(child)],
                                              capture_output=True, text=True, timeout=max(left, 1.0),
                                              cwd=str(destination.parent))
                        ok, said = done.returncode == 0 and piece.is_file(), (done.stderr or done.stdout).strip()
                        tally = done.stdout.strip().splitlines()[-1:] if ok else []
                    except subprocess.TimeoutExpired:
                        ok, said = False, f"no answer within {left:.0f} s"
            except _OutOfTime:
                errors.append(f"{host}: no turn within the wait budget")
                break
            if ok:
                try:
                    try:
                        relay = json.loads(tally[0]) if tally else {}
                    except ValueError:
                        relay = {}
                    with np.load(piece) as loaded:
                        return {name: loaded[name] for name in loaded.files} | {"url": urls[0], "relay": relay}
                finally:
                    piece.unlink(missing_ok=True)
            piece.unlink(missing_ok=True)
            errors.append(f"{urls[0]}: {said.splitlines()[-1][:300] if said else 'no answer'}")
            print(f"fetch: {table['name']} failed a read ({errors[-1]}); trying again", file=sys.stderr)
            if attempt + 1 < tries and clock() + 30 * (attempt + 1) < deadline:
                sleeper(30 * (attempt + 1))
    finally:
        shutil.rmtree(blocks, ignore_errors=True)
    raise RuntimeError(f"{table['name']} failed every try: " + "; ".join(errors[-3:]))


def _year_axis(year: int):
    import numpy as np
    start = (datetime(year, 1, 1) - datetime(1800, 1, 1)).total_seconds() / 3600.0
    count = int((datetime(year + 1, 1, 1) - datetime(year, 1, 1)).total_seconds() // 10800)
    return start + 3.0 * np.arange(count)


def _mirror_download(url: str, plan: dict, destination: Path, policy: dict, *,
                     stop: threading.Event | None = None, clock=time.time) -> dict:
    """``url``'s answer remade from the mirror (module notes) at ``destination``; returns the mirror's receipt.

    A subset: the provider's own selection of times, levels and box (chosen as :func:`_selection` chooses it for the
    twin, on the provider's 1 degree axes), each value the provider's interpolation (the table's ``interpolation``,
    NCEP's budget interpolation for 20CRv3) of the mirror's values; written as the subset service writes a classic
    file, with the provider's variable and coordinate attributes from the table (each file's ``actual_range`` left
    out: it describes the provider's whole yearly file), a ``History`` naming the mirror, and the box's bounds. An
    invariant: the whole provider grid, by the table's ``method`` for it (bilinear with the poles the mean of the
    outermost row, or nearest point)."""
    import numpy as np
    from woof.io.nc_writer_bridge import ClassicSchema
    table, field = plan["table"], plan["field"]
    if field.get("refused"):
        raise ValueError(f"{table['name']} cannot remake it: {field['refused']}")
    mirror_policy = dict(policy, service=table["name"])
    deadline = clock() + float(mirror_policy["wait_budget_seconds"])
    if plan["kind"] == "invariant":
        return _mirror_invariant(url, plan, destination, mirror_policy, stop=stop, deadline=deadline)
    era = table["eras"][plan["era"]]
    query, spacing = plan["query"], plan["resolution"]
    lat_axis, lon_axis = np.arange(-90.0, 90.0 + spacing / 2, spacing), np.arange(0.0, 360.0, spacing)
    time_axis = _year_axis(plan["year"])
    time_attributes = [("units", next(v for k, v, _ in table["coordinate_attributes"]["time"] if k == "units"))]
    picks = {"time": _selection("T", time_axis, query, time_attributes),
             "lat": _selection("Y", lat_axis, query, []), "lon": _selection("X", lon_axis, query, [])}
    chosen = {name: axis[first:last + 1:stride] for (name, (first, stride, last)), axis
              in zip(picks.items(), (time_axis, lat_axis, lon_axis))}
    reach = (max(abs(o) for o in table["interpolation"]["subpoints"]) * spacing
             + float(table.get("margin_degrees", 1.5)))
    read = _mirror_read(table, field["file"].format(year=plan["year"]), {
        "variable": field["source_variable"], "times": chosen["time"].tolist(),
        "lat": [float(chosen["lat"].min()) - reach, float(chosen["lat"].max()) + reach],
        "lon": [float(chosen["lon"].min()) - reach, float(chosen["lon"].max()) + reach]},
        destination, mirror_policy, stop=stop, deadline=deadline, clock=clock)
    values = read["values"]
    levels = field.get("levels")
    if levels is not None:
        have = [float(v) for v in read["levels"]]
        missing = [level for level in levels if level not in have]
        if missing:
            raise ValueError(f"{table['name']}'s {field['file']} has no level {missing}")
        values = values[:, [have.index(float(level)) for level in levels]]
    data = _budget(values, read["lat"], read["lon"], bool(read["ring"]), chosen["lat"], chosen["lon"],
                   table["interpolation"], spacing).astype("f4")
    variable = query.get("var") or plan["stem"]
    dims = ["time"] + (["level"] if levels is not None else []) + ["lat", "lon"]
    shape = data.shape
    schema = ClassicSchema("cdf1")
    dimids = {name: schema.def_dim(name, size) for name, size in zip(dims, shape)}
    written = []
    year_range = [float(time_axis[0]), float(time_axis[-1])]
    vectors = {"time": chosen["time"].astype("f8"), "lat": chosen["lat"].astype("f4"),
               "lon": chosen["lon"].astype("f4")}
    if levels is not None:
        vectors["level"] = np.asarray(levels, dtype="f4")
    for name in dims:
        entries = field["level_attributes"] if name == "level" else table["coordinate_attributes"][name]
        varid = schema.def_var(name, vectors[name].dtype, (dimids[name],))
        for key, value in _mirror_attributes(entries, era, year_range=year_range):
            schema.put_var_attr(varid, key, value)
        written.append((varid, vectors[name]))
    varid = schema.def_var(variable, np.dtype("f4"), tuple(dimids[name] for name in dims))
    overrides = table.get("era_attributes", {}).get(plan["era"], {}).get(plan["key"])
    for key, value in _mirror_attributes(field["variable_attributes"], era, overrides):
        schema.put_var_attr(varid, key, value)
    schema.put_var_attr(varid, "coordinates", "".join(f"{name} " for name in dims))
    written.append((varid, data))
    for key, value in _mirror_attributes(table["globals"], era):
        schema.put_global_attr(key, value)
    schema.put_global_attr("History", f"Remade by woof cf-archive-fetch from {table['name']} ({read['url']}) by "
                                      f"{table['interpolation']['method']} interpolation after the provider's subset "
                                      f"and OPeNDAP services failed this request\nOriginal Dataset = "
                                      f"{urlsplit(url).path.rsplit('/', 1)[-1]}")
    for axis in ("lat", "lon"):
        vector = chosen[axis]
        low, high = float(vector.min()) - spacing / 2, float(vector.max()) + spacing / 2
        if axis == "lon":
            shift = 360.0 * round((float(query["west"]) - low) / 360.0)
            low, high = low + shift, high + shift
        schema.put_global_attr(f"geospatial_{axis}_min", low, dtype="f8")
        schema.put_global_attr(f"geospatial_{axis}_max", high, dtype="f8")
    temporary = destination.with_suffix(destination.suffix + ".part")
    with schema.create(temporary) as writer:
        for varid, vector in written:
            writer.write_var(varid, np.ascontiguousarray(vector))
    temporary.replace(destination)
    return {"served_by": "mirror", "mirror": table["name"], "read": read["url"], "relay": read.get("relay", {}),
            "interpolation": table["interpolation"]["method"], "round_off": table["round_off"]}


def _mirror_invariant(url: str, plan: dict, destination: Path, policy: dict, *, stop, deadline: float) -> dict:
    import numpy as np
    from woof.io.nc_writer_bridge import ClassicSchema
    table, field = plan["table"], plan["field"]
    piece = destination.with_name(f".{destination.name}.mirror.nc")
    errors = []
    for root in table["roots"]:
        try:
            _download(f"{root.rstrip('/')}/{field['file']}", piece, policy, deadline=deadline, stop=stop)
            break
        except RuntimeError as error:
            errors.append(str(error))
    else:
        raise RuntimeError("; ".join(errors))
    try:
        import netCDF4
        from woof.io.netcdf_serialization import netcdf4_session
        with netcdf4_session(), netCDF4.Dataset(str(piece)) as source:
            source.set_auto_mask(False)
            grid = np.asarray(source.variables[field["source_variable"]][:], dtype="f8").reshape(
                source.variables["latitude"].shape + source.variables["longitude"].shape)
            lat = np.asarray(source.variables["latitude"][:], dtype="f8")
            lon = np.asarray(source.variables["longitude"][:], dtype="f8")
    finally:
        piece.unlink(missing_ok=True)
    order = np.argsort(lat)
    lat, grid = lat[order], grid[order]
    spacing = float(field.get("resolution_degrees", 1.0))
    target_lat = np.arange(-90.0, 90.0 + spacing / 2, spacing)
    target_lon = np.arange(0.0, 360.0, spacing)
    if field["method"] == "nearest":
        rows = np.abs(lat[None, :] - target_lat[:, None]).argmin(axis=1)
        step = 360.0 / len(lon)
        columns = np.round(target_lon / step).astype(int) % len(lon)
        values = grid[np.ix_(rows, columns)]
    elif field["method"] == "bilinear-pole-mean":
        values = _budget_weights(target_lat, lat, [0.0], spacing, ring=False) @ grid @ \
            _budget_weights(target_lon, lon, [0.0], spacing, ring=True).T
        values[target_lat <= lat[0]] = grid[0].mean()
        values[target_lat >= lat[-1]] = grid[-1].mean()
    else:
        raise ValueError(f"unknown invariant method {field['method']!r}")
    coordinates = field["coordinates"]
    vectors = {"time": np.asarray(coordinates["time"]["values"], dtype="f8"), "lat": target_lat.astype("f4"),
               "lon": target_lon.astype("f4")}
    schema = ClassicSchema("cdf1")
    dims = field["dimensions"]
    dimids = {name: schema.def_dim(name, len(vectors[name])) for name in dims}
    written = []
    for name in dims:
        varid = schema.def_var(name, vectors[name].dtype, (dimids[name],))
        for key, value in _mirror_attributes(coordinates[name]["attributes"], None):
            schema.put_var_attr(varid, key, value)
        written.append((varid, vectors[name]))
    varid = schema.def_var(field["variable"], np.dtype("f4"), tuple(dimids[name] for name in dims))
    for key, value in _mirror_attributes(field["variable_attributes"], None):
        schema.put_var_attr(varid, key, value)
    written.append((varid, values.astype("f4").reshape(tuple(len(vectors[name]) for name in dims))))
    for key, value in _mirror_attributes(table["globals"], "si"):
        schema.put_global_attr(key, value)
    schema.put_global_attr("History", f"Remade by woof cf-archive-fetch from {table['name']} ({field['file']}) by "
                                      f"{field['method']} interpolation after the provider's file server and OPeNDAP "
                                      f"service failed this request")
    temporary = destination.with_suffix(destination.suffix + ".part")
    with schema.create(temporary) as writer:
        for varid, vector in written:
            writer.write_var(varid, np.ascontiguousarray(vector))
    temporary.replace(destination)
    return {"served_by": "mirror", "mirror": table["name"], "read": field["file"], "interpolation": field["method"],
            "round_off": field.get("round_off", table["round_off"])}


# --------------------------------------------------------------------------- the shared store (module notes)

_STORES: dict = {}


class _Store:
    """``WOOF_CF_ARCHIVE_STORE``: an S3 prefix holding cache entries (``<key>.nc`` and ``<key>.json``)."""

    def __init__(self, uri: str) -> None:
        if not uri.startswith("s3://") or not uri[5:].split("/", 1)[0]:
            raise ValueError(f"{STORE_ENV} must be s3://bucket/prefix/, not {uri!r}")
        try:
            import boto3
        except ImportError:
            raise RuntimeError(f"{STORE_ENV} is set to {uri}, but boto3 is not installed in this environment; "
                               f"install boto3 or unset {STORE_ENV}") from None
        bucket, _, prefix = uri[5:].partition("/")
        self.uri, self.bucket = uri, bucket
        self.prefix = prefix if not prefix or prefix.endswith("/") else prefix + "/"
        self.client = boto3.client("s3")

    def get(self, key: str, data: Path, stamp: Path) -> dict | None:
        """The entry for ``key`` (a request URL with its route suffix) into this machine's cache, or None."""
        name = hashlib.sha256(key.encode("utf-8")).hexdigest()[:40]
        try:
            body = self.client.get_object(Bucket=self.bucket, Key=f"{self.prefix}{name}.json")["Body"].read()
        except Exception as error:  # noqa: BLE001 - a missing or unreadable entry is a miss, never a failure
            missing = "NoSuchKey" in type(error).__name__ or "NoSuchKey" in str(error) or "404" in str(error)
            if not missing:
                print(f"fetch: the shared store {self.uri} could not be read ({error}); asking upstream",
                      file=sys.stderr)
            return None
        try:
            document = json.loads(body)
            if document.get("url") != key:
                return None
            temporary = data.with_suffix(data.suffix + ".store")
            self.client.download_file(self.bucket, f"{self.prefix}{name}.nc", str(temporary))
            if sha256(temporary) != document.get("sha256"):
                temporary.unlink(missing_ok=True)
                return None
            temporary.replace(data)
            _json(stamp, document)
            return document
        except Exception as error:  # noqa: BLE001
            print(f"fetch: the shared store {self.uri} could not be read ({error}); asking upstream", file=sys.stderr)
            return None

    def put(self, key: str, data: Path, document: dict) -> None:
        name = hashlib.sha256(key.encode("utf-8")).hexdigest()[:40]
        try:
            self.client.upload_file(str(data), self.bucket, f"{self.prefix}{name}.nc")
            self.client.put_object(Bucket=self.bucket, Key=f"{self.prefix}{name}.json",
                                   Body=json.dumps(document, sort_keys=True).encode("utf-8"))
        except Exception as error:  # noqa: BLE001 - this start has its file; only the next machine misses it
            print(f"fetch: the shared store {self.uri} could not be written ({error})", file=sys.stderr)


def shared_store() -> _Store | None:
    uri = (os.environ.get(STORE_ENV) or "").strip()
    if not uri:
        return None
    if uri not in _STORES:
        _STORES[uri] = _Store(uri)
    return _STORES[uri]



def _obtain(url: str, destination: Path, policy: dict, *, deadline: float | None = None,
            stop: threading.Event | None = None, variable: str | None = None,
            twin_destination: Path | None = None, mirror_destination: Path | None = None) -> dict | None:
    """``url`` at ``destination`` (None), or, when ``variable`` is named and the service fails it, its OPeNDAP twin's
    answer at ``twin_destination`` (default ``destination``) and the twin's receipt; when the twin fails too and the
    row's mirror holds the file, the mirror's remade answer at ``mirror_destination`` and the mirror's receipt."""
    if variable is None or opendap_twin(url) is None:
        _download(url, destination, policy, deadline=deadline, stop=stop)
        return None
    service = ((policy.get("service") or f"the archive server {urlsplit(url).hostname}") if _service_of(url) == "ncss"
               else f"the THREDDS file server of {urlsplit(url).hostname}")
    failed = None
    down = f"{service} failed on this machine in the last {SUBSET_DOWN_SECONDS // 60} min, so it was not asked"
    plan = mirror_plan(url)
    serving = plan is not None and not plan["field"].get("refused")
    dataset = opendap_twin(url)[0]
    twin_down = (f"its OPeNDAP service failed on this machine in the last {SUBSET_DOWN_SECONDS // 60} min, so it "
                 f"was not asked")
    skip_twin = serving and service_down_left(dataset) > 0  # the mirror is asked next, with no wait on the twin
    then = (f"nor was its OPeNDAP service, which failed too; asking {plan['table']['name']}" if skip_twin
            else "asking its OPeNDAP service")
    if service_down_left(url) <= 0:
        try:
            _download(url, destination, dict(policy, service=service), deadline=deadline, stop=stop, twin=True)
            return None
        except _SubsetFailed as error:
            if error.args[:1] == (_DOWN,):
                failed = down
                print(f"fetch: {failed}; {then}", file=sys.stderr)
            else:
                failed = str(error)
                mark_service_down(url, failed)
                print(f"fetch: {service}: {failed.rsplit(': ', 1)[-1][:200]}; "
                      + (f"{twin_down}; asking {plan['table']['name']}" if skip_twin else
                         f"asking its OPeNDAP service for the same {'subset' if _service_of(url) == 'ncss' else 'file'}"),
                      file=sys.stderr)
    else:
        failed = down
        print(f"fetch: {failed}; {then}", file=sys.stderr)
    twin_failed = None
    if skip_twin:
        twin_failed = twin_down
    else:
        try:
            receipt = _twin_download(url, variable, twin_destination or destination, policy, stop=stop,
                                     hand_over=serving)
            return dict(receipt, service_failure=failed)
        except Abandoned:
            raise
        except _SubsetFailed as error:
            if error.args[:1] == (_DOWN,):
                twin_failed = twin_down
            else:
                twin_failed = str(error)
                mark_service_down(dataset, twin_failed)
        except (RuntimeError, ValueError, OSError) as error:
            twin_failed = str(error)
        if serving:
            print(f"fetch: the OPeNDAP service of {urlsplit(dataset).hostname}: "
                  f"{twin_failed.rsplit(': ', 1)[-1][:200]}; asking {plan['table']['name']}", file=sys.stderr)
    if not serving:
        if stop is not None:
            stop.set()  # both endpoints failed this file: the rest of the acquisition is not asked
        refused = (f"; {plan['table']['name']} cannot remake it: {plan['field']['refused']}"
                   if plan is not None else "")
        raise RuntimeError(f"CF archive acquisition failed on both endpoints: the OPeNDAP twin: {twin_failed}; "
                           f"before it, {failed}{refused}")
    try:
        receipt = _mirror_download(url, plan, mirror_destination or twin_destination or destination, policy,
                                   stop=stop)
    except Abandoned:
        raise
    except (RuntimeError, ValueError, OSError) as error:
        if stop is not None:
            stop.set()  # every route failed this file: the rest of the acquisition is not asked
        raise RuntimeError(f"CF archive acquisition failed on all three routes: {plan['table']['name']}: {error}; "
                           f"before it, the OPeNDAP twin: {twin_failed}; before that, {failed}") from error
    return dict(receipt, service_failure=failed, twin_failure=twin_failed)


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
           stop: threading.Event | None = None, variable: str | None = None, served: dict | None = None) -> bool:
    """``url``'s bytes at ``destination``, from the machine-wide cache when they are there. True when cached.

    With ``variable`` named and ``url`` a THREDDS subset or file URL, a request its service fails is answered by the
    OPeNDAP twin (module notes); its file is cached apart from the service's own bytes, under ``url + TWIN_SUFFIX``,
    and ``served`` (a dict, when given) receives the twin's receipt."""
    twin = variable if variable is not None and opendap_twin(url) is not None else None
    entry = _cache_entry(url)
    if entry is None:
        receipt = _obtain(url, destination, policy, deadline=deadline, stop=stop, variable=twin)
        if receipt is not None and served is not None:
            served.update(receipt)
        return False
    data, stamp = entry
    twin_data, twin_stamp = _cache_entry(url + TWIN_SUFFIX) if twin is not None else (None, None)
    mirror_data, mirror_stamp = _cache_entry(url + MIRROR_SUFFIX) if twin is not None else (None, None)
    store = shared_store()
    # One process downloads a URL; the others (ensemble members, a second sweep) wait for it and copy.
    wait = float(policy.get("wait_budget_seconds", COURTESY_DEFAULTS["wait_budget_seconds"])) + 900
    with fetch_guard.hold("cf-archive-cache", data, timeout_s=wait,
                          progress=lambda message: print(message, file=sys.stderr)):
        cached = _cached_document(stamp)
        if (data.is_file() and cached is not None and cached.get("url") == url
                and cached.get("sha256") == sha256(data)):
            _copy_in(data, destination)
            return True
        for other, other_data, other_stamp in ((TWIN_SUFFIX, twin_data, twin_stamp),
                                               (MIRROR_SUFFIX, mirror_data, mirror_stamp)):
            if other_data is None:
                continue
            cached = _cached_document(other_stamp)
            if (other_data.is_file() and cached is not None and cached.get("url") == url + other
                    and cached.get("sha256") == sha256(other_data)):
                _copy_in(other_data, destination)  # this machine's answer to the same request by another route
                if served is not None:
                    served.update(cached.get("served") or {})
                return True
        if store is not None:
            for key, key_data, key_stamp in ((url, data, stamp), (url + TWIN_SUFFIX, twin_data, twin_stamp),
                                             (url + MIRROR_SUFFIX, mirror_data, mirror_stamp)):
                if key_data is None:
                    continue
                document = store.get(key, key_data, key_stamp)
                if document is not None:
                    print(f"fetch: {destination.name} from the shared store {store.uri}", file=sys.stderr)
                    _copy_in(key_data, destination)
                    if served is not None:
                        served.update(document.get("served") or {})
                    return True
        if stop is not None and stop.is_set():
            raise Abandoned("another file of this acquisition was refused")
        receipt = _obtain(url, data, policy, deadline=deadline, stop=stop, variable=twin, twin_destination=twin_data,
                          mirror_destination=mirror_data)
        made, made_stamp, key = ((data, stamp, url) if receipt is None
                                 else (mirror_data, mirror_stamp, url + MIRROR_SUFFIX)
                                 if receipt.get("served_by") == "mirror"
                                 else (twin_data, twin_stamp, url + TWIN_SUFFIX))
        document = {"url": key, "sha256": sha256(made), "bytes": made.stat().st_size,
                    "fetched": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    **({"served": receipt} if receipt is not None else {})}
        _json(made_stamp, document)
        if store is not None:
            store.put(key, made, document)
        _copy_in(made, destination)
        if receipt is not None and served is not None:
            served.update(receipt)
        return False


def _forget(url: str) -> None:
    """Drop ``url`` from the cache, with its twin's and its mirror's answers (its bytes failed validation)."""
    for key in (url, url + TWIN_SUFFIX, url + MIRROR_SUFFIX):
        for path in _cache_entry(key) or ():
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


def _set_aside(path: Path, *, tag: str, source: str) -> None:
    """Move ``path`` aside and say where it went; nothing is deleted."""
    aside = fetch_guard.quarantine(path, tag=tag)
    print(f"fetch {source}: moved {path.name} aside to {aside.name}", file=sys.stderr)


def examine(folder, *, items, identity) -> object:
    """What ``folder`` holds for this subset, a :class:`woof.fetch_folder.Found`; writes nothing."""
    from woof.fetch_examine import CHANGED, NO_RECEIPT, holds_files
    from woof.fetch_folder import Found
    folder, found = Path(folder), Found()
    if not holds_files(folder):
        return found
    old = _cached_document(folder / REQUEST_NAME)
    if old is None:
        found.other = NO_RECEIPT
    elif old != identity:
        found.other = "its receipt is for another request"
    for item in items:
        path = folder / item["name"]
        if not path.exists():
            continue
        stamp = _cached_document(path.with_suffix(".nc.fetch.json"))
        if stamp is None:
            found.refused[path.name] = "no receipt says where it came from"
        elif stamp.get("url") != item["url"]:
            found.refused[path.name] = "it is another subset of this archive"
        elif stamp.get("sha256") != sha256(path):
            found.refused[path.name] = CHANGED
        else:
            found.usable[path.name] = stamp
    # The fixed fields bound from those files: the fetch writes the pair again
    # unless each is the one the other names.
    bound, receipt = folder / "invariant.nc", folder / "invariant.provenance.json"
    if (bound.exists() or receipt.exists()) and not (
            bound.is_file() and (_cached_document(receipt) or {}).get("supplement_sha256") == sha256(bound)):
        for path in (bound, receipt):
            if path.exists():
                found.refused[path.name] = "it and the file it was written with do not name each other"
    return found


def acquire(*, source: str, cycle: datetime, hours: int, cadence: int | None,
            area, out: Path, workers: int = 2, force: bool = False, settled=None) -> dict:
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
                    _set_aside(path, tag="previous-request", source=source)
        _json(request_path, identity)

        policy = courtesy(source)
        deadline = time.time() + float(policy["wait_budget_seconds"])

        def transfer(item, stop):
            destination = out / item["name"]
            stamp = destination.with_suffix(".nc.fetch.json")
            beside = None if settled is None else settled.place(item["name"])
            if beside is not None and not stamp.exists():
                _json(stamp, beside)  # found to match beside this folder, and linked here
            cached = _cached_document(stamp)
            reusable = (destination.is_file() and cached is not None
                        and cached.get("url") == item["url"] and cached.get("sha256") == sha256(destination))
            served = dict(cached.get("served") or {}) if reusable else {}
            if not reusable:
                if destination.exists():
                    _set_aside(destination, tag="unverified", source=source)
                _fetch(item["url"], destination, policy, deadline=deadline, stop=stop,
                       variable=item["variable"], served=served)
            try:
                _validate(destination, item, metadata)
            except ValueError:
                fetch_guard.quarantine(destination, tag="invalid-cf")
                _forget(item["url"])
                raise
            entry = {"path": item["name"], "bytes": destination.stat().st_size,
                     "sha256": sha256(destination), "url": item["url"], "variable": item["variable"],
                     "primary": item["primary"], "reused": reusable}
            if served:
                entry["served"] = served  # the OPeNDAP twin or the mirror answered this file (module notes)
            _json(stamp, entry)
            route = ("" if not served else f", from {served.get('mirror')}" if served.get("served_by") == "mirror"
                     else ", through OPeNDAP")
            print(f"fetch {source}: {item['name']} ({entry['bytes']} bytes{route})", file=sys.stderr)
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
                _set_aside(supplement, tag="unverified", source=source)
            if receipt_path.exists():
                _set_aside(receipt_path, tag="unverified", source=source)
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
    area, settled = _resolve_area(args), None
    if area is not None:
        from woof.fetch import _settle_folder
        times = validate_window(source, cycle, args.hours, args.cadence)
        identity = request_identity(source, times, area)
        settled = _settle_folder(args, {"request": identity}, partial(
            examine, items=plans(source, times, area), identity=identity))
    manifest = acquire(source=source, cycle=cycle, hours=args.hours, cadence=args.cadence,
                       area=area, out=args.out,
                       workers=args.fetch_workers or 2, force=args.force_refetch,
                       settled=settled)
    print(json.dumps(manifest, sort_keys=True, allow_nan=False))
    return 0
