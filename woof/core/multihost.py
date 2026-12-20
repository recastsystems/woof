"""One split domain on several machines: ``[devices] hosts`` (EXPERIMENTAL, opt-in).

``[devices] hosts = "hostA:0-7,hostB:0-7"`` (or ``--hosts``) runs the ranked
domain of :mod:`tilestream.ranks` with its ranks on more than one machine.
Without it nothing in this module runs and a one-host split is the 3.0.14
road, unchanged.

THE SHAPE
---------
Ranks are dealt to hosts in rank order (row-major over the slab grid), each
host's cards in the order listed: ``a:0-7,b:0-7`` on a 2x8 grid gives host a
the southern row and host b the northern one, one seam between them.

The command runs on the first host.  Every other host runs the same forecast
command (started here over ``ssh``, or as a local process for a ``local<N>``
virtual host), with ``WOOF_MULTIHOST_JOIN`` set and its own ``--outdir``
(``<outdir>.multihost/host<N>``).  So every host reads the same prepared
inputs from the same paths, builds the same pinned host store and the same
boundary tables, and runs the same forecast loop; each builds and steps only
its own ranks.  The hosts meet:

* at every halo exchange (after each step, between RK stages, and in the
  radiation call), through NCCL send/recv of the same packed seam bands a
  one-host run copies between cards (:mod:`tilestream.crosshost`);
* whenever a rank's interior lands in the host store (frame downloads,
  drains, checkpoints): every host sends the windows its ranks wrote and
  writes the others' windows, so every host's store equals a one-host
  run's store, and the forecast loop on every host takes the same branches.
  A frame download's windows cross on the session's frame-share thread
  (:class:`FrameShares`), in download order, while the model steps on; the
  frame's reader waits for them.  Drains and checkpoints cross on the
  stepping thread;
* at the domain reductions that read every rank (the WRF CFL fold, the
  stability fold, the radiation-halo agreement).

The first host writes the run's files.  Every other host writes the same
files into its own folder, a check that comes free: the hosts' history files
must be equal word for word.

Messages between hosts carry the name of the operation; a host that reaches
a different operation than the first host stops the run (``MultiHostError``)
instead of mixing bytes.  A host that exits stops the others.

NCCL (BSD-3-Clause) is loaded at run time as an installed library and never
shipped: ``WOOF_NCCL_LIBRARY``, then the ``nvidia-nccl-cu13`` /
``nvidia-nccl-cu12`` pip packages, then ``libnccl.so.2`` on the loader path.
"""
from __future__ import annotations

from dataclasses import dataclass
import ctypes
import ctypes.util
import json
import os
from pathlib import Path
import queue
import secrets
import shlex
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Sequence

ENV_JOIN = "WOOF_MULTIHOST_JOIN"
ENV_SSH = "WOOF_MULTIHOST_SSH"
ENV_TIMEOUT = "WOOF_MULTIHOST_TIMEOUT"
ENV_ADDRESS = "WOOF_MULTIHOST_ADDRESS"
ENV_PORT = "WOOF_MULTIHOST_PORT"
ENV_NCCL_LIBRARY = "WOOF_NCCL_LIBRARY"

#: The TCP links each joined host opens to the first host.  ``step`` carries
#: what the stepping thread exchanges (drain and checkpoint windows, CFL and
#: stability folds); ``sweep`` what rank threads exchange inside a step (the
#: radiation agreement, seam band checks); ``frame`` the windows of frame
#: downloads, moved by the frame-share thread while the model steps;
#: ``ctl`` the start and the end.
CHANNELS = ("ctl", "step", "sweep", "frame")
#: Channels one thread owns: each host walks its operations in one order,
#: and a second thread would interleave with it in an order the other hosts
#: need not share.
_ONE_THREAD_CHANNELS = ("step", "frame")

_FORWARD_PREFIXES = ("GPUWM_", "NCCL_", "CUPY_", "PYTHON", "OMP_", "OPENBLAS_",
                     "RAYON_", "FI_", "UCX_", "CUDA_CACHE", "TMPDIR")
_FORWARD_NAMES = ("PATH", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "XDG_CACHE_HOME", "HOME")
_NOT_FORWARDED = ("CUDA_VISIBLE_DEVICES", "NCCL_HOSTID", ENV_JOIN)
_FRAME = struct.Struct("!IQ")


class MultiHostError(RuntimeError):
    """A host could not join, failed, or reached a different operation."""


# -- the host list -------------------------------------------------------------

@dataclass(frozen=True)
class HostSpec:
    name: str
    cards: tuple[int, ...]
    launch: str   # "self" (the first host), "local" (a virtual host here) or "ssh"


def _cards(text: str) -> tuple[int, ...]:
    cards: list[int] = []
    for item in str(text).split("+"):
        item = item.strip()
        if not item:
            raise ValueError("empty card entry")
        if "-" in item:
            low, high = (int(value) for value in item.split("-", 1))
            if high < low:
                raise ValueError(f"card range {item} runs backwards")
            cards.extend(range(low, high + 1))
        else:
            cards.append(int(item))
    if any(card < 0 for card in cards):
        raise ValueError("card ordinals are non-negative")
    return tuple(cards)


def parse_hosts(value) -> tuple[HostSpec, ...]:
    """``"name:cards,name:cards"`` (cards ``a-b`` or ordinals joined by
    ``+``), or a list of such entries.  The first host is where the command
    runs; a name starting with ``local`` is a virtual host on that machine."""
    if isinstance(value, (list, tuple)):
        entries = [str(entry).strip() for entry in value if str(entry).strip()]
    else:
        entries = [e.strip() for e in str(value).replace(";", ",").split(",") if e.strip()]
    if not entries:
        raise ValueError("hosts needs at least one host:cards entry")
    hosts, names = [], set()
    for index, entry in enumerate(entries):
        name, sep, cards = entry.rpartition(":")
        if not sep or not name:
            raise ValueError(f"hosts entry {entry!r} needs host:cards (for example hostA:0-7)")
        if name in names:
            raise ValueError(f"hosts names {name!r} twice; list each host once with all its cards")
        names.add(name)
        try:
            parsed = _cards(cards)
        except ValueError as error:
            raise ValueError(f"hosts entry {entry!r}: {error}") from None
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"hosts entry {entry!r} names a card twice: NCCL takes one "
                             "rank per card, and two ranks of one host on one card "
                             "would be one NCCL device twice")
        launch = "self" if index == 0 else ("local" if name.startswith("local") else "ssh")
        hosts.append(HostSpec(name, parsed, launch))
    return tuple(hosts)


def hosts_text(hosts: Sequence[HostSpec]) -> str:
    return ",".join(f"{h.name}:{'+'.join(str(c) for c in h.cards)}" for h in hosts)


def host_of_rank(hosts: Sequence[HostSpec]) -> tuple[int, ...]:
    """Rank order, host by host: the first host's cards take ranks 0.."""
    out = []
    for index, host in enumerate(hosts):
        out.extend([index] * len(host.cards))
    return tuple(out)


def is_virtual(hosts: Sequence[HostSpec]) -> bool:
    return any(h.name.startswith("local") for h in hosts)


# -- framing -------------------------------------------------------------------

def _recv_exact(sock: socket.socket, size: int) -> bytearray:
    out = bytearray(size)
    view = memoryview(out)
    got = 0
    while got < size:
        n = sock.recv_into(view[got:], min(size - got, 64 << 20))
        if not n:
            raise MultiHostError("a host closed its link (it stopped or failed)")
        got += n
    return out


def _recv_into(sock: socket.socket, view: memoryview) -> None:
    """Fill ``view`` (a flat byte view) from ``sock``."""
    got, size = 0, len(view)
    while got < size:
        n = sock.recv_into(view[got:], min(size - got, 64 << 20))
        if not n:
            raise MultiHostError("a host closed its link (it stopped or failed)")
        got += n


def _tune(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for option in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, option, 32 << 20)
        except OSError:
            pass


class Link:
    """One TCP link: framed messages, each naming its operation."""

    def __init__(self, sock: socket.socket, *, name: str, timeout: float):
        self.sock = sock
        self.name = name
        self.timeout = float(timeout)
        self.lock = threading.Lock()
        self.sent = self.received = 0
        sock.settimeout(self.timeout)

    def send(self, tag: str, meta: Any, payload: bytes | bytearray | memoryview = b"") -> None:
        head = json.dumps({"tag": tag, "meta": meta}).encode()
        self.sock.sendall(_FRAME.pack(len(head), len(payload)) + head)
        if len(payload):
            self.sock.sendall(payload)
        self.sent += _FRAME.size + len(head) + len(payload)

    def recv(self, tag: str):
        try:
            head_size, size = _FRAME.unpack(_recv_exact(self.sock, _FRAME.size))
            head = json.loads(bytes(_recv_exact(self.sock, head_size)))
            payload = _recv_exact(self.sock, size) if size else bytearray()
        except socket.timeout as error:
            raise MultiHostError(f"{self.name}: no message for {tag!r} in {self.timeout:.0f} s "
                                 "(another host stopped or is stuck)") from error
        self.received += _FRAME.size + head_size + size
        if head.get("tag") != tag:
            raise MultiHostError(
                f"{self.name}: the hosts left lockstep: this host is at {tag!r}, the other "
                f"sent {head.get('tag')!r}; stopped rather than mixing their bytes")
        return head.get("meta"), payload

    def send_windows(self, tag: str, rows: list, views: list) -> int:
        """One message: ``rows`` (each window's place) as its head, then each
        window's bytes, copied out one window at a time as it is sent."""
        import numpy as np
        size = sum(int(view.size) for view in views)
        head = json.dumps({"tag": tag, "meta": rows}).encode()
        self.sock.sendall(_FRAME.pack(len(head), size) + head)
        for view in views:
            if view.size:
                self.sock.sendall(memoryview(np.ascontiguousarray(view).reshape(-1)))
        self.sent += _FRAME.size + len(head) + size
        return size

    def recv_windows(self, tag: str, place) -> tuple[list, int]:
        """Receive one :meth:`send_windows` message: each window's bytes land
        in ``place(row)`` (a uint8 view of the store) as they arrive."""
        import numpy as np
        try:
            head_size, size = _FRAME.unpack(_recv_exact(self.sock, _FRAME.size))
            head = json.loads(bytes(_recv_exact(self.sock, head_size)))
            if head.get("tag") != tag:
                raise MultiHostError(
                    f"{self.name}: the hosts left lockstep: this host is at {tag!r}, the other "
                    f"sent {head.get('tag')!r}; stopped rather than mixing their bytes")
            rows = head.get("meta") or []
            views = [place(row) for row in rows]
            if sum(int(view.size) for view in views) != size:
                raise MultiHostError(f"{self.name}: {tag}: the other host sent {size} bytes "
                                     f"for windows of {sum(int(v.size) for v in views)}")
            scratch = None
            for view in views:
                if not view.size:
                    continue
                if view.flags.c_contiguous:
                    _recv_into(self.sock, memoryview(view.reshape(-1)))
                    continue
                if scratch is None or scratch.size < view.size:
                    scratch = np.empty(max(int(v.size) for v in views), np.uint8)
                part = scratch[:view.size]
                _recv_into(self.sock, memoryview(part))
                view[...] = part.reshape(view.shape)
        except socket.timeout as error:
            raise MultiHostError(f"{self.name}: no message for {tag!r} in {self.timeout:.0f} s "
                                 "(another host stopped or is stuck)") from error
        self.received += _FRAME.size + head_size + size
        return rows, size

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def _connect(address: str, port: int, token: str, kind: str, host: int, *,
             timeout: float) -> socket.socket:
    deadline = time.monotonic() + float(timeout)
    last = None
    while time.monotonic() < deadline:
        try:
            sock = socket.create_connection((address, int(port)), timeout=30.0)
            _tune(sock)
            hello = json.dumps(dict(token=token, kind=kind, host=int(host))).encode()
            sock.sendall(_FRAME.pack(len(hello), 0) + hello)
            return sock
        except OSError as error:
            last = error
            time.sleep(0.5)
    raise MultiHostError(f"could not reach the first host at {address}:{port} for the "
                         f"{kind} link in {timeout:.0f} s ({last})")


class _Rendezvous:
    """The first host's listener: every link arrives named (kind, host) with the run's token."""

    def __init__(self, port: int, token: str):
        self.token = token
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", int(port)))
        self.sock.listen(256)
        self.port = int(self.sock.getsockname()[1])
        self._arrived: dict[tuple[str, int], socket.socket] = {}
        self._condition = threading.Condition()
        self._closed = False
        threading.Thread(target=self._accept, name="gpuwm-multihost-rendezvous",
                         daemon=True).start()

    def _accept(self) -> None:
        while not self._closed:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._hello, args=(conn,), daemon=True).start()

    def _hello(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(30.0)
            head_size, _ = _FRAME.unpack(_recv_exact(conn, _FRAME.size))
            if head_size > 4096:
                raise ValueError("oversized hello")
            hello = json.loads(bytes(_recv_exact(conn, head_size)))
            if hello.get("token") != self.token:
                raise ValueError("wrong token")
            key = (str(hello["kind"]), int(hello["host"]))
            _tune(conn)
        except (OSError, ValueError, KeyError, MultiHostError):
            try:
                conn.close()
            except OSError:
                pass
            return
        with self._condition:
            self._arrived[key] = conn
            self._condition.notify_all()

    def wait(self, kind: str, host: int, timeout: float, failed=None) -> socket.socket:
        key = (kind, int(host))
        deadline = time.monotonic() + float(timeout)
        with self._condition:
            while key not in self._arrived:
                reason = failed() if failed is not None else None
                if reason:
                    raise MultiHostError(f"host {host} never opened its {kind} link: {reason}")
                left = deadline - time.monotonic()
                if left <= 0:
                    raise MultiHostError(f"host {host} did not open its {kind} link in "
                                         f"{timeout:.0f} s (it failed before joining, or "
                                         "cannot reach this host's address and port)")
                self._condition.wait(min(left, 2.0))
            return self._arrived.pop(key)

    def close(self) -> None:
        self._closed = True
        try:
            self.sock.close()
        except OSError:
            pass


def _ssh_hostname(target: str) -> str | None:
    """The address ssh itself connects to for ``target`` (an alias's HostName), or None."""
    try:
        shown = subprocess.run(["ssh", "-G", target], capture_output=True, text=True, timeout=15,
                               stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    for line in shown.stdout.splitlines():
        key, _, value = line.partition(" ")
        if key.lower() == "hostname" and value.strip():
            return value.strip()
    return None


def _route_address(target: str) -> str:
    """This machine's address on its route to ``target``: where the other hosts meet the first.

    ``target`` may be an ssh alias.  THE BREAKAGE THIS PREVENTS (11 Dec 2026, a two-machine --hosts run whose second
    host was an ssh alias): the resolver did not know the alias, and the fallback, this machine's own host name, is 127.0.1.1
    on Debian and Ubuntu, so the joined host was sent to meet itself and would have waited out the join timeout.
    """
    names = [target]
    for name in names:
        try:
            address = socket.gethostbyname(name)
        except OSError:
            if name == target and (alias := _ssh_hostname(target)) and alias != target:
                names.append(alias)
            continue
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect((address, 22))
            return probe.getsockname()[0]
        except OSError:
            continue
        finally:
            probe.close()
    raise MultiHostError(f"[devices] hosts: cannot find this machine's address on the route to {target!r} (the "
                         f"resolver and `ssh -G {target}` give no reachable address); name it with {ENV_ADDRESS}")


def _die_with_parent() -> None:
    try:
        ctypes.CDLL(None).prctl(1, int(signal.SIGKILL), 0, 0, 0)
    except Exception:
        pass


# -- the session ---------------------------------------------------------------

_SESSION = None


def session():
    """This process's multi-host session, or None (a one-host run)."""
    return _SESSION


def _join_env() -> dict | None:
    raw = os.environ.get(ENV_JOIN)
    return json.loads(raw) if raw else None


def host_index() -> int:
    """This process's host: 0 on the first host (and on every one-host run)."""
    if _SESSION is not None:
        return _SESSION.host_index
    join = _join_env()
    return 0 if join is None else int(join["host"])


def joined_outdir(outdir: Path, host: int) -> Path:
    """Where a joined host writes: beside the first host's folder."""
    outdir = Path(outdir)
    return outdir.parent / f"{outdir.name}.multihost" / f"host{int(host)}"


def map_restart(path, host: int):
    """A joined host's own copy of a checkpoint the first host names.

    The first host's checkpoint ``<run>/x`` was written on a joined host as
    ``<run>.multihost/host<N>/x``; each host resumes from its own disk.  The
    path is kept when no such copy exists here (a shared folder)."""
    if path is None:
        return None
    path = Path(path)
    for parent in path.parents:
        if parent == parent.parent:
            break
        candidate = joined_outdir(parent, host) / path.relative_to(parent)
        if candidate.exists():
            return candidate
        # A checkpoint's name ends in its own set id (``..._13_00_00__<id>.npz``),
        # which differs between the hosts' copies of the same instant.
        stem, sep, rest = candidate.name.partition("__")
        if sep and candidate.parent.is_dir():
            suffix = "".join(Path(rest).suffixes)
            matches = sorted(candidate.parent.glob(f"{stem}__*{suffix}"))
            if len(matches) == 1:
                return matches[0]
    return path


class Session:
    """Links between this host and the others, and the NCCL ranks of this host."""

    def __init__(self, hosts: tuple[HostSpec, ...], index: int, timeout: float):
        self.hosts = hosts
        self.host_index = int(index)
        self.nhosts = len(hosts)
        self.timeout = float(timeout)
        self.links: dict[str, Any] = {}
        self.nccl = None
        self.counters = {name: 0 for name in CHANNELS}
        self.bytes_moved = {name: 0 for name in CHANNELS}
        self.seconds = {name: 0.0 for name in CHANNELS}
        self.finished = False

    # The collective every exchange is built on: each host's (meta, payload),
    # in host order, on every host.  Through the first host: a star, so the
    # first host relays; at two hosts that is a direct exchange.
    def _own(self, channel: str, tag: str) -> None:
        """The stepping thread's channel and the frame-share thread's: one
        thread each, so its operations come in one order on every host.
        Another thread here would interleave with it in an order the other
        hosts need not share."""
        if channel not in _ONE_THREAD_CHANNELS:
            return
        me = threading.get_ident()
        holder = self.__dict__.setdefault(f"_{channel}_thread", me)
        if holder != me:
            owner = "stepping thread's" if channel == "step" else f"{channel} thread's"
            raise MultiHostError(
                f"[devices] hosts: {tag!r} reached the {owner} channel "
                f"from another thread ({threading.current_thread().name}); its order "
                "across hosts would not be defined")

    def _next(self, channel: str, tag: str) -> str:
        self._own(channel, tag)
        seq = self.counters[channel]
        self.counters[channel] = seq + 1
        return f"{tag}#{seq}"

    def allgather(self, channel: str, tag: str, payload=b"", meta=None):
        started = time.perf_counter()
        full = self._next(channel, tag)
        if self.host_index == 0:
            rows = [(meta, bytes(payload) if not isinstance(payload, (bytes, bytearray)) else payload)]
            for host in range(1, self.nhosts):
                link = self.links[channel][host]
                with link.lock:
                    rows.append(link.recv(full))
            metas = [row[0] for row in rows]
            sizes = [len(row[1]) for row in rows]
            for host in range(1, self.nhosts):
                link = self.links[channel][host]
                with link.lock:
                    link.send(full, {"metas": metas, "sizes": sizes}, b"")
                    for index, row in enumerate(rows):
                        # A host already holds its own row.
                        if index != host and len(row[1]):
                            link.sock.sendall(row[1])
                            link.sent += len(row[1])
        else:
            link = self.links[channel]
            with link.lock:
                link.send(full, meta, payload)
                combined, _ = link.recv(full)
                rows = []
                for host, (m, size) in enumerate(zip(combined["metas"], combined["sizes"])):
                    if host == self.host_index:
                        rows.append((meta, payload))
                    else:
                        rows.append((m, _recv_exact(link.sock, size) if size else bytearray()))
                        link.received += size
        self.bytes_moved[channel] += sum(len(r[1]) for r in rows)
        self.seconds[channel] += time.perf_counter() - started
        return rows

    def agree(self, channel: str, tag: str, value) -> list:
        """Every host's small JSON ``value``, in host order."""
        return [m for m, _ in self.allgather(channel, tag, b"", meta=value)]

    def check_same(self, channel: str, tag: str, value) -> None:
        """Stop unless every host computed the same small JSON ``value``."""
        values = self.agree(channel, tag, value)
        if any(v != values[0] for v in values[1:]):
            raise MultiHostError(f"the hosts disagree on {tag}: {values}")

    def exchange_windows(self, channel: str, tag: str, rows: list, views: list, place) -> int:
        """Every host's store windows into every host's store, both ways at once.

        ``rows`` names this host's windows and ``views`` holds their bytes
        (uint8 views of the store); ``place(row)`` is the store view a row
        names.  Every host sends its windows to the first host while the first
        host sends its own to every host, so each link carries both
        directions at the same time; with three hosts or more the first host
        then sends each host the windows of the others from its store, which
        holds them all by then.  Bytes are copied window by window as they go
        out and land in place as they arrive.  Returns the bytes received."""
        started = time.perf_counter()
        full = self._next(channel, tag)
        received = 0
        failures: list[BaseException] = []

        def sending(link):
            def send():
                try:
                    link.send_windows(full, rows, views)
                except BaseException as error:   # noqa: BLE001 - raised on the caller's thread
                    failures.append(error)
            thread = threading.Thread(target=send, name=f"gpuwm-multihost-{channel}-send",
                                      daemon=True)
            thread.start()
            return thread

        def finish(threads):
            for thread in threads:
                thread.join()
            if failures:
                raise failures[0]

        if self.host_index == 0:
            links = self.links[channel]
            senders = [sending(links[host]) for host in range(1, self.nhosts)]
            theirs = {}
            try:
                for host in range(1, self.nhosts):
                    theirs[host], size = links[host].recv_windows(full, place)
                    received += size
            finally:
                finish(senders)
            for host in range(1, self.nhosts) if self.nhosts > 2 else ():
                relay = [row for other in range(1, self.nhosts) if other != host
                         for row in theirs[other]]
                links[host].send_windows(f"{full}/relay", relay, [place(r) for r in relay])
        else:
            link = self.links[channel]
            sender = sending(link)
            try:
                _rows, size = link.recv_windows(full, place)
                received += size
                if self.nhosts > 2:
                    _rows, size = link.recv_windows(f"{full}/relay", place)
                    received += size
            finally:
                finish([sender])
        self.bytes_moved[channel] += received + sum(int(view.size) for view in views)
        self.seconds[channel] += time.perf_counter() - started
        return received

    def frame_shares(self) -> "FrameShares":
        """This session's frame-share thread (made on first use)."""
        shares = self.__dict__.get("_frame_shares")
        if shares is None:
            shares = self._frame_shares = FrameShares(self)
        return shares

    def _stop_frame_shares(self) -> None:
        shares = self.__dict__.pop("_frame_shares", None)
        if shares is not None:
            shares.stop()

    def receipt(self) -> dict:
        shares = self.__dict__.get("_frame_shares")
        return dict(hosts=[dict(name=h.name, cards=list(h.cards), launch=h.launch)
                           for h in self.hosts],
                    host_index=self.host_index,
                    exchanges={name: self.counters[name] for name in CHANNELS},
                    tcp_bytes={name: self.bytes_moved[name] for name in CHANNELS},
                    tcp_seconds={name: round(self.seconds[name], 3) for name in CHANNELS},
                    frame_shares=None if shares is None else shares.receipt(),
                    nccl=None if self.nccl is None else self.nccl.receipt(),
                    nccl_hostid=os.environ.get("NCCL_HOSTID"))


class LaunchSession(Session):
    """The first host: the rendezvous, every other host's process, the links."""

    def __init__(self, hosts, *, runner_argv, outdir, timeout,
                 module="woof.prepared_single_domain_forecast"):
        super().__init__(hosts, 0, timeout)
        self.module = module
        token = os.environ.get("WOOF_MULTIHOST_TOKEN") or secrets.token_hex(16)
        self.rendezvous = _Rendezvous(int(os.environ.get(ENV_PORT, "0") or 0), token)
        self.token = token
        self.outdir = Path(outdir)
        self.runner_argv = list(runner_argv)
        self.processes: dict[int, subprocess.Popen] = {}
        self.failures: dict[int, str] = {}
        self.logs: dict[int, str] = {}
        self.lifelines: dict[int, socket.socket] = {}
        self.address = self._address()
        if is_virtual(hosts):
            # NCCL takes "same machine" from its host hash: a virtual host
            # gets its own, so its halos take NCCL's network path as between
            # machines.
            os.environ["NCCL_HOSTID"] = self._hostid(0)

    def _hostid(self, host: int) -> str:
        return f"{socket.gethostname()}:{self.hosts[host].name}"

    def _address(self) -> str:
        named = os.environ.get(ENV_ADDRESS)
        if named:
            return named
        remote = [h for h in self.hosts[1:] if h.launch == "ssh"]
        return "127.0.0.1" if not remote else _route_address(remote[0].name)

    def _argv(self, host: int) -> list[str]:
        argv = list(self.runner_argv)
        mine = str(joined_outdir(self.outdir, host))
        for index, token in enumerate(argv):
            if token in ("--outdir", "--out") and index + 1 < len(argv):
                argv[index + 1] = mine
            elif token.startswith(("--outdir=", "--out=")):
                argv[index] = f"{token.split('=', 1)[0]}={mine}"
        return [sys.executable, "-m", self.module, *argv]

    def start(self) -> None:
        side = self.outdir.parent / f"{self.outdir.name}.multihost"
        side.mkdir(parents=True, exist_ok=True)
        for host in range(1, self.nhosts):
            spec = self.hosts[host]
            join = dict(address=self.address, port=self.rendezvous.port, token=self.token,
                        host=host, hosts=hosts_text(self.hosts), timeout=self.timeout)
            argv = self._argv(host)
            log_path = side / f"host{host}.log"
            self.logs[host] = str(log_path)
            log = open(log_path, "wb")
            if spec.launch == "local":
                env = dict(os.environ)
                env[ENV_JOIN] = json.dumps(join)
                env["NCCL_HOSTID"] = self._hostid(host)
                process = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, cwd=os.getcwd(),
                                           preexec_fn=_die_with_parent)
            else:
                forwarded = {k: v for k, v in os.environ.items()
                             if (k in _FORWARD_NAMES or k.startswith(_FORWARD_PREFIXES))
                             and k not in _NOT_FORWARDED and "TOKEN" not in k
                             and "KEY" not in k and "SECRET" not in k and "PASSWORD" not in k}
                forwarded[ENV_JOIN] = json.dumps(join)
                remote = "mkdir -p {0} {3} && cd {0} && exec env {1} {2}".format(
                    shlex.quote(os.getcwd()),
                    " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(forwarded.items())),
                    " ".join(shlex.quote(t) for t in argv), shlex.quote(str(side)))
                ssh = os.environ.get(ENV_SSH, "ssh -o BatchMode=yes -o ServerAliveInterval=15")
                process = subprocess.Popen([*shlex.split(ssh), spec.name, remote], stdout=log,
                                           stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                           preexec_fn=_die_with_parent)
            log.close()
            self.processes[host] = process
            threading.Thread(target=self._watch, args=(host, process),
                             name=f"gpuwm-multihost-watch-{host}", daemon=True).start()
        print(f"[devices] hosts: started {self.nhosts - 1} other host(s) "
              f"({', '.join(h.name for h in self.hosts[1:])}); rendezvous "
              f"{self.address}:{self.rendezvous.port}; their logs in {side}", flush=True)
        self.connect_links()

    def connect_links(self) -> None:
        """Wait for every other host's lifeline and links."""
        for host in range(1, self.nhosts):
            self.lifelines[host] = self.rendezvous.wait(
                "lifeline", host, self.timeout, failed=lambda h=host: self.failures.get(h))
        self.links = {name: {} for name in CHANNELS}
        for name in CHANNELS:
            for host in range(1, self.nhosts):
                sock = self.rendezvous.wait(name, host, self.timeout,
                                            failed=lambda h=host: self.failures.get(h))
                self.links[name][host] = Link(sock, name=f"{name}-0-{host}", timeout=self.timeout)

    def _watch(self, host: int, process: subprocess.Popen) -> None:
        code = process.wait()
        if code != 0 and not self.finished:
            tail = ""
            try:
                tail = Path(self.logs[host]).read_bytes()[-3000:].decode(errors="replace")
            except OSError:
                pass
            self.failures[host] = f"host {host} ({self.hosts[host].name}) exited with code {code}"
            print(f"[devices] hosts: {self.failures[host]}; its log {self.logs[host]} ends:\n"
                  f"{tail}\n[devices] hosts: stopping this host too", file=sys.stderr, flush=True)
            # A rank of this host may be waiting on the device for a halo the
            # stopped host will never send; nothing would end that wait.
            os._exit(3)

    def finish(self) -> dict:
        """Every host is done: say so on the lifelines, wait for the others to exit."""
        self.finished = True
        self._stop_frame_shares()
        for sock in self.lifelines.values():
            try:
                sock.sendall(b"D")
            except OSError:
                pass
        codes = {}
        for host, process in self.processes.items():
            try:
                codes[host] = process.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                codes[host] = "killed after timeout"
        self.close()
        return codes

    def abort(self) -> None:
        self.finished = True
        for process in self.processes.values():
            if process.poll() is None:
                try:
                    process.kill()
                except OSError:
                    pass
        self.close()

    def close(self) -> None:
        self._stop_frame_shares()
        for links in self.links.values():
            for link in links.values():
                link.close()
        for sock in self.lifelines.values():
            try:
                sock.close()
            except OSError:
                pass
        self.rendezvous.close()

    def receipt(self) -> dict:
        out = super().receipt()
        out.update(role="first host", address=self.address, port=self.rendezvous.port,
                   logs=self.logs, exit_codes={str(h): p.poll() for h, p in self.processes.items()})
        return out


class JoinedHost(Session):
    """Any other host: its links to the first host, and the lifeline."""

    def __init__(self, hosts, join: dict):
        super().__init__(hosts, int(join["host"]), float(join.get("timeout", 3600)))
        self.address, self.port, self.token = str(join["address"]), int(join["port"]), str(join["token"])
        self.lifeline = _connect(self.address, self.port, self.token, "lifeline",
                                 self.host_index, timeout=self.timeout)
        # It waits for the whole run: no read timeout (the connect's 30 s
        # stopped every joined host 30 s into its first run).
        self.lifeline.settimeout(None)
        threading.Thread(target=self._watch_lifeline, name="gpuwm-multihost-lifeline",
                         daemon=True).start()
        self.links = {}
        for name in CHANNELS:
            sock = _connect(self.address, self.port, self.token, name, self.host_index,
                            timeout=self.timeout)
            self.links[name] = Link(sock, name=f"{name}-{self.host_index}-0", timeout=self.timeout)

    def _watch_lifeline(self) -> None:
        done = False
        try:
            while True:
                data = self.lifeline.recv(1)
                if not data:
                    break
                if data == b"D":
                    done = True
                    break
        except OSError:
            pass
        if not done and not self.finished:
            print(f"[devices] hosts: host {self.host_index}: the first host stopped; "
                  "stopping this host", file=sys.stderr, flush=True)
            os._exit(3)

    def finish(self) -> dict:
        self.finished = True
        self._stop_frame_shares()
        for link in self.links.values():
            link.close()
        try:
            self.lifeline.close()
        except OSError:
            pass
        return {}

    def abort(self) -> None:
        self.finish()

    def receipt(self) -> dict:
        out = super().receipt()
        out.update(role=f"joined host {self.host_index}", first_host=f"{self.address}:{self.port}")
        return out


def begin(options, *, runner_argv, outdir, module="woof.prepared_single_domain_forecast"):
    """Start (first host) or join (other hosts) the run ``options.hosts`` names.

    Returns the session, or None when ``options`` names no hosts.  Idempotent
    in one process."""
    global _SESSION
    hosts = getattr(options, "hosts", None)
    if not hosts:
        return None
    if _SESSION is not None:
        return _SESSION
    timeout = float(os.environ.get(ENV_TIMEOUT, "3600"))
    join = _join_env()
    specs = tuple(HostSpec(name, tuple(cards), "self" if i == 0 else
                           ("local" if str(name).startswith("local") else "ssh"))
                  for i, (name, cards) in enumerate(hosts))
    if join is not None:
        if str(join.get("hosts")) != hosts_text(specs):
            raise MultiHostError(f"this joined host was started for hosts {join.get('hosts')!r} "
                                 f"but its command names {hosts_text(specs)!r}")
        _SESSION = JoinedHost(specs, join)
    else:
        _SESSION = LaunchSession(specs, runner_argv=runner_argv, outdir=outdir, timeout=timeout,
                                 module=module)
        _SESSION.start()
    return _SESSION


def end(*, failed: bool = False) -> dict:
    """The run is over on this host (``failed``: it stopped with an error)."""
    global _SESSION
    current, _SESSION = _SESSION, None
    if current is None:
        return {}
    if failed:
        current.abort()
        return {}
    return current.finish()


# -- NCCL ------------------------------------------------------------------------

_DATATYPE_UINT8 = 1
_UNIQUE_ID_BYTES = 128
_LIBRARY = None
_LIBRARY_PATH = None
_LIBRARY_LOCK = threading.Lock()


class _UniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_char * _UNIQUE_ID_BYTES)]


def _nccl_candidates() -> list[str]:
    named = os.environ.get(ENV_NCCL_LIBRARY)
    if named:
        return [named]
    found = []
    try:
        import nvidia.nccl as package
        for root in getattr(package, "__path__", ()):
            path = Path(root) / "lib" / "libnccl.so.2"
            if path.is_file():
                found.append(str(path))
    except ImportError:
        pass
    system = ctypes.util.find_library("nccl")
    if system:
        found.append(system)
    found.append("libnccl.so.2")
    return found


def nccl_library():
    global _LIBRARY, _LIBRARY_PATH
    with _LIBRARY_LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        errors, lib = [], None
        for candidate in _nccl_candidates():
            try:
                lib = ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
                _LIBRARY_PATH = candidate
                break
            except OSError as error:
                errors.append(f"{candidate}: {error}")
        if lib is None:
            raise MultiHostError(
                "[devices] hosts needs NCCL on every host for its cross-host halos; "
                "`pip install nvidia-nccl-cu13` (CUDA 13) or `nvidia-nccl-cu12` in this "
                f"environment, or name the library in {ENV_NCCL_LIBRARY}; " + "; ".join(errors))
        p, v, i, s = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
        lib.ncclGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        lib.ncclGetUniqueId.argtypes = [ctypes.POINTER(_UniqueId)]
        lib.ncclCommInitRank.argtypes = [ctypes.POINTER(p), i, _UniqueId, i]
        lib.ncclCommDestroy.argtypes = [p]
        lib.ncclCommAbort.argtypes = [p]
        lib.ncclGetErrorString.argtypes = [i]
        lib.ncclGetErrorString.restype = ctypes.c_char_p
        lib.ncclSend.argtypes = [v, s, i, i, p, p]
        lib.ncclRecv.argtypes = [v, s, i, i, p, p]
        lib.ncclGroupStart.argtypes = []
        lib.ncclGroupEnd.argtypes = []
        for name in ("ncclGetVersion", "ncclGetUniqueId", "ncclCommInitRank", "ncclCommDestroy",
                     "ncclCommAbort", "ncclSend", "ncclRecv", "ncclGroupStart", "ncclGroupEnd"):
            getattr(lib, name).restype = ctypes.c_int
        _LIBRARY = lib
        return lib


def _nccl_check(code: int, call: str) -> None:
    if code in (0, 7):   # ncclSuccess, ncclInProgress
        return
    text = nccl_library().ncclGetErrorString(int(code))
    raise MultiHostError(f"{call} failed: NCCL error {code}: "
                         f"{text.decode(errors='replace') if text else '?'}")


def nccl_version() -> str:
    value = ctypes.c_int()
    _nccl_check(nccl_library().ncclGetVersion(ctypes.byref(value)), "ncclGetVersion")
    code = int(value.value)
    major, rest = divmod(code, 10000) if code >= 10000 else divmod(code, 1000)
    minor, patch = divmod(rest, 100)
    return f"{major}.{minor}.{patch}"


class NcclRanks:
    """This host's ranks of one NCCL communicator: rank = the domain rank."""

    def __init__(self, session: Session, nranks: int, local: Sequence[tuple[int, int]]):
        import cupy as cp
        lib = nccl_library()
        self.lib = lib
        self.nranks = int(nranks)
        self.local = [(int(r), int(d)) for r, d in local]
        if session.host_index == 0:
            handle = _UniqueId()
            _nccl_check(lib.ncclGetUniqueId(ctypes.byref(handle)), "ncclGetUniqueId")
            uid = ctypes.string_at(ctypes.addressof(handle), _UNIQUE_ID_BYTES)
        else:
            uid = b""
        rows = session.allgather("ctl", "nccl-unique-id", uid)
        uid = bytes(rows[0][1])
        handle = _UniqueId()
        ctypes.memmove(ctypes.addressof(handle), uid, _UNIQUE_ID_BYTES)
        self.comms = [ctypes.c_void_p() for _ in self.local]
        result: dict[str, Any] = {}

        def init():
            try:
                codes = [lib.ncclGroupStart()]
                for comm, (rank, dev) in zip(self.comms, self.local):
                    cp.cuda.runtime.setDevice(dev)
                    codes.append(lib.ncclCommInitRank(ctypes.byref(comm), self.nranks, handle, rank))
                codes.append(lib.ncclGroupEnd())
                result["codes"] = codes
            except BaseException as error:   # noqa: BLE001 - reported on the caller's thread
                result["error"] = error

        worker = threading.Thread(target=init, name="gpuwm-nccl-init", daemon=True)
        worker.start()
        worker.join(session.timeout)
        if worker.is_alive():
            raise MultiHostError(f"ncclCommInitRank did not complete in {session.timeout:.0f} s; "
                                 "a host never joined the communicator")
        if "error" in result:
            raise result["error"]
        for code in result["codes"]:
            _nccl_check(code, "ncclCommInitRank")
        self.by_rank = {rank: comm for comm, (rank, _dev) in zip(self.comms, self.local)}
        self.version = nccl_version()
        self.sends = self.recvs = self.bytes_sent = self.bytes_received = 0
        self._destroyed = False

    def group_start(self) -> None:
        _nccl_check(self.lib.ncclGroupStart(), "ncclGroupStart")

    def group_end(self) -> None:
        _nccl_check(self.lib.ncclGroupEnd(), "ncclGroupEnd")

    def send(self, rank: int, pointer: int, nbytes: int, peer: int, stream: int) -> None:
        _nccl_check(self.lib.ncclSend(ctypes.c_void_p(int(pointer)), ctypes.c_size_t(int(nbytes)),
                                      _DATATYPE_UINT8, int(peer), self.by_rank[int(rank)],
                                      ctypes.c_void_p(int(stream))), "ncclSend")
        self.sends += 1
        self.bytes_sent += int(nbytes)

    def recv(self, rank: int, pointer: int, nbytes: int, peer: int, stream: int) -> None:
        _nccl_check(self.lib.ncclRecv(ctypes.c_void_p(int(pointer)), ctypes.c_size_t(int(nbytes)),
                                      _DATATYPE_UINT8, int(peer), self.by_rank[int(rank)],
                                      ctypes.c_void_p(int(stream))), "ncclRecv")
        self.recvs += 1
        self.bytes_received += int(nbytes)

    def receipt(self) -> dict:
        return dict(version=self.version, library=_LIBRARY_PATH, ranks=self.nranks,
                    local=[dict(rank=r, card=d) for r, d in self.local],
                    sends=self.sends, recvs=self.recvs,
                    bytes_sent=self.bytes_sent, bytes_received=self.bytes_received)

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        for comm in self.comms:
            self.lib.ncclCommDestroy(comm)


def nccl_ranks(session: Session, nranks: int, local) -> NcclRanks:
    """The session's communicator, made once (every host calls this together)."""
    if session.nccl is None:
        session.nccl = NcclRanks(session, nranks, local)
    elif session.nccl.local != [(int(r), int(d)) for r, d in local] or session.nccl.nranks != nranks:
        raise MultiHostError("a second split domain asked for a different NCCL rank layout")
    return session.nccl


# -- the domain's CFL ---------------------------------------------------------------

def cfl_source(take):
    """``take`` (woof.core.dycore.take_wrf_cfl) folded over every host.

    Each host's ``take`` folds its own cards' rows; the domain's vertical and
    horizontal CFL are the maxima over hosts (the fold's words 0 and 3 are
    maxima of non-negative values, so the maximum of the hosts' answers is the
    one-host answer).  A one-host run gets ``take`` itself."""
    def source(grid_id):
        vert, horiz = take(grid_id)
        current = session()
        if current is None:
            return vert, horiz
        rows = current.agree("step", f"cfl-{int(grid_id)}", [float(vert), float(horiz)])
        return max(float(r[0]) for r in rows), max(float(r[1]) for r in rows)
    return source if _SESSION is not None or _join_env() is not None else take


# -- the host store ----------------------------------------------------------------

def plan_regions(plan, store) -> list[tuple]:
    """``[(name, z, y0, y1, xb0, xb1)]`` the scatter ``plan`` writes into ``store``."""
    out = []
    for copy in plan.copies:
        out.append((copy.name, int(copy.depth), int(copy.dst_y), int(copy.dst_y + copy.height),
                    int(copy.dst_x), int(copy.dst_x + copy.w_bytes)))
    return out


def _region_view(array, depth, y0, y1, xb0, xb1):
    import numpy as np
    flat = np.asarray(array)
    ny, nx = flat.shape[-2], flat.shape[-1]
    planes = flat.reshape(-1, ny, nx).view(np.uint8)
    return planes[:depth, y0:y1, xb0:xb1]


def share_store(session: Session, tag: str, writes, stores, *, channel: str = "step") -> int:
    """Every host's rank windows into every host's store.

    ``writes`` is ``[(store_index, regions)]`` for this host's ranks (what
    their scatter plans wrote), ``stores`` the stores by index, the same on
    every host.  ``channel`` is the stepping thread's (drains, checkpoints)
    or ``frame``, the frame-share thread's, whose windows go both ways at
    once (:meth:`Session.exchange_windows`).  Returns the bytes received."""
    import numpy as np
    if channel == "frame":
        rows, views = [], []
        for store_index, regions in writes:
            for name, depth, y0, y1, xb0, xb1 in regions:
                rows.append([int(store_index), name, depth, y0, y1, xb0, xb1])
                views.append(_region_view(stores[store_index][name], depth, y0, y1, xb0, xb1))
        return session.exchange_windows(
            channel, tag, rows, views,
            lambda row: _region_view(stores[int(row[0])][row[1]], *row[2:]))
    meta, chunks = [], []
    for store_index, regions in writes:
        for name, depth, y0, y1, xb0, xb1 in regions:
            view = _region_view(stores[store_index][name], depth, y0, y1, xb0, xb1)
            chunks.append(np.ascontiguousarray(view).reshape(-1))
            meta.append([int(store_index), name, depth, y0, y1, xb0, xb1])
    payload = (np.concatenate(chunks) if chunks else np.zeros(0, np.uint8)).tobytes()
    rows = session.allgather("step", tag, payload, meta=meta)
    received = 0
    for host, (their_meta, their_payload) in enumerate(rows):
        if host == session.host_index:
            continue
        data = np.frombuffer(their_payload, dtype=np.uint8)
        offset = 0
        for store_index, name, depth, y0, y1, xb0, xb1 in their_meta:
            view = _region_view(stores[int(store_index)][name], depth, y0, y1, xb0, xb1)
            size = view.size
            view[...] = data[offset:offset + size].reshape(view.shape)
            offset += size
        if offset != data.size:
            raise MultiHostError(f"{tag}: host {host} sent {data.size} bytes for windows of {offset}")
        received += offset
    return received


class FrameShare:
    """One frame download's windows on their way between hosts."""

    def __init__(self, tag: str):
        self.tag = tag
        self.error: BaseException | None = None
        self.received = 0
        self.seconds = 0.0
        self.ready_seconds = 0.0
        self._done = threading.Event()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def wait(self) -> float:
        """Block until every host's windows of this frame are in this host's
        store; raise what stopped them.  Returns the seconds waited."""
        started = time.perf_counter()
        self._done.wait()
        if self.error is not None:
            raise MultiHostError(f"[devices] hosts: the windows of {self.tag} did not cross "
                                 f"hosts: {self.error}") from self.error
        return time.perf_counter() - started


class FrameShares:
    """The thread that moves frame downloads' windows between hosts.

    THE BREAKAGE THIS PREVENTS: the stepping thread waited for each frame's
    copies to the host and then moved every rank window to every host over
    TCP before it stepped again: 38.7 and 42.7 s of each hourly frame on 16
    cards on two machines (CONUS 1799 x 1059 x 50, 9 Dec 2026), so the model
    stood still while the frame crossed.  Here the stepping thread only queues
    the share; this thread waits for the frame's copies and exchanges the
    windows (``frame`` channel), one frame after another in the order they
    were queued, which is the order every host queues them.  What reads the
    frame (the writer, a drain, a checkpoint) waits for :class:`FrameShare`.
    """

    def __init__(self, session: Session):
        self.session = session
        self.queue: "queue.Queue[tuple | None]" = queue.Queue()
        self.failure: BaseException | None = None
        self.shares = 0
        self.bytes_received = 0
        self.seconds: list[float] = []
        self.ready_seconds: list[float] = []
        self.thread = threading.Thread(target=self._run, name="gpuwm-multihost-frame-share",
                                       daemon=True)
        self.thread.start()

    def submit(self, tag: str, ready, writes, stores) -> FrameShare:
        """Queue one share.  ``ready()`` returns once this host's windows of
        the frame are in its store (the frame's copies to the host); then
        :func:`share_store` moves ``writes`` (``[(store_index, regions)]``)
        between the hosts' ``stores``."""
        share = FrameShare(tag)
        self.queue.put((share, ready, writes, stores))
        return share

    def _run(self) -> None:
        while True:
            job = self.queue.get()
            if job is None:
                return
            share, ready, writes, stores = job
            try:
                if self.failure is not None:
                    raise MultiHostError(f"an earlier frame share failed ({self.failure})")
                started = time.perf_counter()
                ready()
                crossed = time.perf_counter()
                share.received = share_store(self.session, share.tag, writes, stores,
                                             channel="frame")
                share.ready_seconds = crossed - started
                share.seconds = time.perf_counter() - crossed
                self.shares += 1
                self.bytes_received += share.received
                self.seconds.append(round(share.seconds, 6))
                self.ready_seconds.append(round(share.ready_seconds, 6))
            except BaseException as error:   # noqa: BLE001 - raised to the frame's reader
                self.failure = self.failure or error
                share.error = error
            finally:
                share._done.set()

    def stop(self) -> None:
        self.queue.put(None)

    def receipt(self) -> dict:
        ordered = sorted(self.seconds)
        return dict(shares=self.shares, bytes_received=self.bytes_received,
                    seconds_total=round(sum(self.seconds), 6),
                    seconds_max=ordered[-1] if ordered else None,
                    seconds=list(self.seconds), ready_seconds=list(self.ready_seconds),
                    failed=None if self.failure is None else str(self.failure))
