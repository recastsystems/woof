"""Kept-alive connections for publication probes.

A publication check asks a host about every object of a lead: a HEAD, or a
one-byte GET (:data:`woof.fetch_endpoints.CONFIRM_RANGE`) where a host
refuses HEAD.  :func:`urllib.request.urlopen` opens a new TCP and TLS
connection for each of them and sends ``Connection: close``.

Named breakage (WOOF canary gate 2026-11-10, row icon-offgrid-3-1-0.5,
run_e515f5f4331317e5): ICON global's start needs are about 234 bz2 objects
on opendata.dwd.de.  From a US box a fresh TLS connection to that host
costs about 2.6 s and a request on an open one about 0.17 s (measured with
curl, 2026-11-10), so the worker's readiness probe took 52-58 s
and ``woof go`` asked the same objects again before its first byte moved:
the largest part of the run's 214 s preparation, with the CPU idle.

:func:`probe_urlopen` answers the same question with the same HTTP status
semantics as ``urlopen`` (2xx returned, 4xx/5xx raised as
:class:`urllib.error.HTTPError` with the answer body, redirects followed by
``urlopen`` itself), on HTTP/1.1 connections kept open per host and reused
by the next probe.  Only bodiless probes take this path: a HEAD, or a GET
of :data:`PROBE_RANGE`.  Everything else, and any request a configured
proxy would carry, goes to ``urlopen`` exactly as before -- except a whole
object's GET (no ``Range``) to a host whose ``host_policy`` row says
``"keep_alive": true``: it streams on a kept-alive connection, which goes
back to the pool once its body has been read to the end.

Named breakage for the GETs (WOOF run_7e63dba1265397ed, 26 Nov 2026, ICON-D2
600 x 500 km, 6 h, from a us-east-2 box): 4,796 one-message objects of
0.07-0.8 MB from opendata.dwd.de, ten at a time, each in its own object-door
process on a new TCP and TLS connection.  Every object paid about 1.2 s before its first useful byte
(a 68 kB HHL level took 1.15 s, a 650 kB model level 1.64 s) and the ten
connections together moved 3.9 MB/s: 15.5 of the run's 18 minutes were the
fetch.  A connection that stays open pays the TLS set-up once per
connection instead of once per object.  A transfer that has to be asked
again (a ``Range`` for the rest of a slow file, on purpose on a fresh
connection) still goes to ``urlopen``.
"""

from __future__ import annotations

import http.client
import io
import ssl
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, getproxies, proxy_bypass, urlopen

#: The only GET a probe sends (``fetch_endpoints.CONFIRM_RANGE``).
PROBE_RANGE = "bytes=0-0"
#: Idle connections kept per host.  Bounded so idle sockets stay well under
#: the box's outbound cap (fetch-width-rows.json: stalls near 150 sockets).
IDLE_PER_HOST = 16
#: An idle connection older than this is closed rather than reused: nginx's
#: default keepalive_timeout is 75 s, and a reuse after the host closed it
#: costs a failed send before the retry on a new connection.
IDLE_SECONDS = 50.0
#: Largest answer body read so its connection can be reused.  A host that
#: ignores the one-byte range and starts sending the whole object is never
#: read: that connection is closed instead.
REUSE_BODY_BYTES = 64 * 1024

_STALE = (http.client.RemoteDisconnected, http.client.BadStatusLine,
          ConnectionResetError, ConnectionAbortedError, BrokenPipeError)

_lock = threading.Lock()
_idle: dict[tuple[str, str, int], list[tuple[float, http.client.HTTPConnection]]] = {}
_context: ssl.SSLContext | None = None


def _ssl_context() -> ssl.SSLContext:
    # What urlopen uses when no context is given (http.client's default).
    global _context
    if _context is None:
        _context = ssl._create_default_https_context()  # noqa: SLF001
    return _context


def _header(request: Request, name: str) -> str | None:
    for key, value in request.header_items():
        if key.lower() == name.lower():
            return value
    return None


def kept_alive(request: Request) -> bool:
    """Whether ``request`` is a bodiless probe this module serves."""

    if request.data is not None:
        return False
    parts = urlsplit(request.full_url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    method = request.get_method()
    if method == "GET":
        if _header(request, "Range") != PROBE_RANGE:
            return False
    elif method != "HEAD":
        return False
    if parts.scheme in getproxies() and not proxy_bypass(parts.hostname):
        return False
    return True


def keep_alive_host(host: str) -> bool:
    """Whether ``host``'s ``host_policy`` row asks for whole-object GETs on kept-alive connections."""

    from woof import fetch_endpoints
    return fetch_endpoints._policy().get(host.lower(), {}).get("keep_alive") is True  # noqa: SLF001


def kept_alive_get(request: Request) -> bool:
    """Whether ``request`` is a whole-object GET this module streams on a kept-alive connection."""

    if request.data is not None or request.get_method() != "GET" or _header(request, "Range") is not None:
        return False
    parts = urlsplit(request.full_url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    if parts.scheme in getproxies() and not proxy_bypass(parts.hostname):
        return False
    return keep_alive_host(parts.netloc)


def _key(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return parts.scheme, parts.hostname or "", port


def _take(key, timeout, *, fresh: bool = False) -> tuple[http.client.HTTPConnection, bool]:
    """An idle connection to ``key`` (and True), or a new one (and False).

    ``fresh`` skips the idle ones: the retry after a stale connection.  The
    concrete breakage it prevents (WOOF hex start sweep, 25 Nov 2026): the
    deep-soil donor's HEADs for seven hours at once had left several idle
    connections to NOAA's bucket, all closed by the host together; the
    retry "on a new connection" took the next idle one, which was stale
    too, and the HEAD failed with ``RemoteDisconnected``."""

    now = time.monotonic()
    connection = None
    with _lock:
        stack = _idle.get(key, [])
        while stack and not fresh:
            since, connection = stack.pop()
            if now - since <= IDLE_SECONDS:
                break
            connection.close()
            connection = None
    if connection is not None:
        connection.timeout = timeout
        if connection.sock is not None:
            connection.sock.settimeout(timeout)
        return connection, True
    scheme, host, port = key
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout,
                                           context=_ssl_context()), False
    return http.client.HTTPConnection(host, port, timeout=timeout), False


def _give_back(key, connection: http.client.HTTPConnection) -> None:
    with _lock:
        stack = _idle.setdefault(key, [])
        if len(stack) < IDLE_PER_HOST:
            stack.append((time.monotonic(), connection))
            return
    connection.close()


def _finish(key, connection, response) -> bytes:
    """Read a small answer body and keep the connection, or close it."""

    length = response.length
    if response.will_close or response.chunked or length is None or length > REUSE_BODY_BYTES:
        response.close()
        connection.close()
        return b""
    body = response.read()
    _give_back(key, connection)
    return body


def close_idle() -> None:
    """Close every idle probe connection (tests, and a process winding down)."""

    with _lock:
        stacks = list(_idle.values())
        _idle.clear()
    for stack in stacks:
        for _, connection in stack:
            connection.close()


class ProbeResponse:
    """The parts of a urllib response a probe reads, on a kept-alive connection."""

    def __init__(self, url, response, body):
        self.url = url
        self.status = self.code = response.status
        self.reason = response.reason
        self.headers = self.msg = response.headers
        self._body = io.BytesIO(body)

    def getcode(self):
        return self.status

    def info(self):
        return self.headers

    def geturl(self):
        return self.url

    def read(self, amount=-1):
        return self._body.read(amount)

    def close(self):
        self._body.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class StreamedResponse:
    """A whole object's answer streamed on a kept-alive connection (``kept_alive_get``).

    Reads like urlopen's response.  Closing it gives the connection back to the pool only when the body was read
    to its end and the host did not ask to close; a body left unread (a caller that stops early, a timeout, a
    stop) closes the connection, so a half-read answer is never followed by another request on it.
    """

    def __init__(self, url, key, connection, response):
        self.url = url
        self.status = self.code = response.status
        self.reason = response.reason
        self.headers = self.msg = response.headers
        self._key, self._connection, self._response = key, connection, response

    def getcode(self):
        return self.status

    def info(self):
        return self.headers

    def geturl(self):
        return self.url

    def read(self, amount=None):
        return self._response.read(amount)

    def read1(self, amount=-1):
        return self._response.read1(amount)

    def close(self):
        connection, self._connection = self._connection, None
        if connection is None:
            return
        response = self._response
        if response.isclosed() and not response.will_close:
            _give_back(self._key, connection)
        else:
            response.close()
            connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass


def probe_urlopen(request: Request | str, timeout: float | None = None):
    """``urlopen(request, timeout)`` for a probe, on a kept-alive connection.

    Also a whole-object GET to a ``keep_alive`` host (:func:`kept_alive_get`): its 2xx answer is returned
    unread, as a :class:`StreamedResponse`.
    """

    if isinstance(request, str):
        request = Request(request)
    streamed = not kept_alive(request) and kept_alive_get(request)
    if not streamed and not kept_alive(request):
        return urlopen(request) if timeout is None else urlopen(request, timeout=timeout)
    parts = urlsplit(request.full_url)
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    headers = {key: value for key, value in request.header_items()
               if key.lower() not in ("host", "connection")}
    key = _key(request.full_url)
    method = request.get_method()
    for attempt in (1, 2):
        connection, reused = _take(key, timeout, fresh=attempt > 1)
        try:
            connection.request(method, target, headers=headers)
            response = connection.getresponse()
        except _STALE:
            connection.close()
            if reused and attempt == 1:
                continue          # the host closed an idle connection: ask on a new one
            raise
        except OSError as error:
            connection.close()
            if isinstance(error, TimeoutError):
                raise
            raise URLError(error) from error
        except BaseException:
            connection.close()
            raise
        break
    if streamed and 200 <= int(response.status) < 300:
        return StreamedResponse(request.full_url, key, connection, response)
    body = _finish(key, connection, response)
    status = int(response.status)
    if 300 <= status < 400:
        # urllib's redirect handling, unchanged: urlopen follows it.
        return urlopen(request) if timeout is None else urlopen(request, timeout=timeout)
    if not 200 <= status < 300:
        raise HTTPError(request.full_url, status, response.reason, response.headers,
                        io.BytesIO(body))
    return ProbeResponse(request.full_url, response, body)


__all__ = ["IDLE_PER_HOST", "PROBE_RANGE", "ProbeResponse", "StreamedResponse", "close_idle",
           "keep_alive_host", "kept_alive", "kept_alive_get", "probe_urlopen"]
