"""One transient-failure retry for hexcore's downloads.

A request that fails on a passing network fault (a reset, a dropped or refused connection, a timeout, a body cut
short of its Content-Length, an answer of HTTP 408, 425, 429 or 5xx) is made again, up to ``ATTEMPTS`` times in all,
with a pause of 1, 2, 4 ... seconds (at most 15) between tries.  Any other answer (HTTP 404, a server that ignores a
byte range, a body that fails its own check) stops at once, as before, with the same exception the site raised.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.10 release, 17 Dec 2026): a flaky network stopped three release legs at
fetches that tried once (a physics table, a release file cut short, a gfs_v17 soil-colour tile).  Those three were
fixed where they broke.  The other download sites of hexcore (the cycle probe, the S2S climatology, energy, products
and OLR fetches, the chemistry listing and file, the preset assets, the gfs_v17 GEFS and ERA5 rows, the IBTrACS file,
the observation referee, the stochastic GFS ranges, the bench's prepbufr) tried once or kept a body cut short, and the
HRRR surface carry's three tries kept a cut body too: a run on a flaky network stopped at the first reset of any of
them, or went on from a short file.
"""
from __future__ import annotations

import errno
import http.client
import socket
import ssl
import time
import urllib.error
import urllib.request
from typing import Any, Callable, TypeVar

T = TypeVar("T")

#: Tries in all, the first included.
ATTEMPTS = 4
#: HTTP answers that say "not now": the request is made again.
TRANSIENT_HTTP = frozenset({408, 425, 429})
_TRANSIENT_ERRNO = frozenset(getattr(errno, name) for name in (
    "ECONNRESET", "ECONNABORTED", "ECONNREFUSED", "ETIMEDOUT", "EPIPE", "ENETUNREACH", "EHOSTUNREACH", "ENETDOWN",
    "EHOSTDOWN", "ENETRESET") if hasattr(errno, name))
#: The pause before each new try (tests set it to a no-op).
_sleep = time.sleep


class ShortBody(http.client.IncompleteRead):
    """A body that ended before its Content-Length: Python's HTTP client returns such a body without an error when
    the connection closes, so the byte count is the only witness of the cut."""


def transient(error: BaseException) -> bool:
    """True when ``error`` is a passing network fault that a new request may not meet."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code in TRANSIENT_HTTP or error.code >= 500
    if isinstance(error, urllib.error.URLError):
        reason = error.reason
        return isinstance(reason, BaseException) and transient(reason)
    if isinstance(error, http.client.HTTPException):     # IncompleteRead, RemoteDisconnected, BadStatusLine
        return True
    if isinstance(error, ssl.SSLCertVerificationError):  # a certificate the machine does not trust stays untrusted
        return False
    if isinstance(error, socket.gaierror):               # a name that does not resolve now, but may in a moment
        return error.errno == getattr(socket, "EAI_AGAIN", None)
    if isinstance(error, (ConnectionError, TimeoutError, ssl.SSLError)):
        return True
    if isinstance(error, OSError):
        return error.errno in _TRANSIENT_ERRNO
    return False


def retrying(attempt: Callable[[], T], *, attempts: int = ATTEMPTS,
             between: Callable[[], Any] | None = None) -> T:
    """``attempt()``, made again on a transient failure; the last failure, or any other, is raised unchanged.

    ``between`` runs before each new try (a site that writes a partial file clears it there)."""
    for number in range(attempts):
        try:
            return attempt()
        except Exception as error:   # noqa: BLE001 (only a transient one is held; every other is raised as it came)
            if not transient(error) or number + 1 >= attempts:
                raise
            _sleep(min(2.0 ** number, 15.0))
            if between is not None:
                between()
    raise AssertionError("unreachable")   # pragma: no cover


def check_length(response: Any, count: int) -> None:
    """Raise :class:`ShortBody` when ``count`` bytes fall short of (or run past) the answer's Content-Length."""
    headers = getattr(response, "headers", None)
    expected = headers.get("Content-Length") if headers is not None else None
    if expected is not None and str(expected).strip().isdigit() and count != int(expected):
        raise ShortBody(b"", int(expected) - count)


def _opener(opener: Callable[..., Any] | None) -> Callable[..., Any]:
    # urllib's own, looked up at the call (a site that imported urlopen by name passes its own)
    return opener if opener is not None else urllib.request.urlopen


def open_url(request: Any, *, timeout: float, opener: Callable[..., Any] | None = None) -> Any:
    """``urlopen(request)``, tried again until the server answers (only the connection and the status are retried
    here; a caller that reads a body retries the whole read with :func:`retrying`)."""
    return retrying(lambda: _opener(opener)(request, timeout=timeout))


def read_url(request: Any, *, timeout: float, limit: int | None = None,
             opener: Callable[..., Any] | None = None) -> bytes:
    """The whole body of ``request``, the request made again on a transient failure or a body cut short.

    With ``limit``, at most ``limit + 1`` bytes are read, so a caller can refuse an answer larger than it allows."""
    def attempt() -> bytes:
        with _opener(opener)(request, timeout=timeout) as response:
            body = response.read() if limit is None else response.read(limit + 1)
            if limit is None or len(body) <= limit:
                check_length(response, len(body))
            return body
    return retrying(attempt)


def copy_url(request: Any, path, *, timeout: float, block: int = 1 << 20,
             opener: Callable[..., Any] | None = None) -> int:
    """The body of ``request`` written over ``path`` (created or truncated on each try), the request made again on a
    transient failure or a body cut short; returns the bytes written."""
    def attempt() -> int:
        with _opener(opener)(request, timeout=timeout) as response, open(path, "wb") as out:
            count = 0
            while True:
                chunk = response.read(block)
                if not chunk:
                    break
                out.write(chunk)
                count += len(chunk)
            check_length(response, count)
            return count
    return retrying(attempt)
