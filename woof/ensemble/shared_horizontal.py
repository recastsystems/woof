"""One horizontal step per forcing time for the members of one start (ens-startup share-prep).

The ensemble door prepares every member of a start together: the centre,
its physics arms, its lower-boundary members and its roster anomaly
members share one download.  Each preparation then mapped every forcing
time onto the model grid again (``interpolate_era5_to_lambert``) before its
own column stages.  The mapped fields depend only on the decoded source,
the grid and its land mask, which the members of one source binding share
by construction (the binding's source half holds the whole configuration
except the member's run selectors and its anomaly).

:class:`HorizontalBank` builds each forcing time's mapped fields once.  The
first preparation to claim a time builds it, as it always did, and writes
a host copy into the bank folder; a later one waits for that file and
takes its own copy onto its own current device.  Every value is the bytes
the first build made, so a member's prepared arrays are what its own build
would have made (the share-prep proof compares the prepared arrays byte
for byte against per-member preparation).  A member's anomaly and its
column stages still run on its own copy.

Each member's preparation runs in its own process (``woof prep`` relaunches
``woof.mapped_direct``), so the bank is a folder, and the door's binding
reaches the child through :func:`child_environment` (with the decode
bank's binding, :mod:`woof.mapped_composition`, which before this rode
only a context variable the child never saw) and :func:`inherited_bindings`.

EXPERIMENTAL, opt-in: ``WOOF_SHARED_HORIZONTAL=1``.  Measured on a 32-core
host's CPU route at 518 x 380 x 49 (12 roster rows, 48 h, 2026-12-11): the eight centre
preparations built 18 forcing times (21.5 s) and reused 126 (150.5 s of
mapping not repeated), but moving the copies through the bank folder took
441.3 s, and the whole preparation was not faster.  The mapping costs more
on a busy card (3-60 s a time on the 2026-12-10 box), which is where it may
pay; it stays off until measured there.  Off, or with no bank bound, a
preparation is unchanged.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
from types import MappingProxyType

_CURRENT: ContextVar["HorizontalBank | None"] = ContextVar("shared_horizontal", default=None)
ENV_HORIZONTAL = "WOOF_SHARED_HORIZONTAL_BANK"
ENV_COMPOSITION = "WOOF_SHARED_COMPOSITION_BANK"
#: A member waits this long for another member's build before building its own.
WAIT_LIMIT_SECONDS = 3600.0


def enabled() -> bool:
    return os.environ.get("WOOF_SHARED_HORIZONTAL", "0") in ("1", "true", "on")


def _cupy():
    try:
        import cupy
    except ImportError:                      # a CPU-only install
        return None
    return cupy


def _to_host(value):
    """A detached host copy of one mapped snapshot (or any part of one)."""
    cp = _cupy()
    if cp is not None and isinstance(value, cp.ndarray):
        return ("device", cp.asnumpy(value, order="A"))
    import numpy as np
    if isinstance(value, np.ndarray):
        return ("host", value.copy(order="K"))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return ("dataclass", type(value), {item.name: _to_host(getattr(value, item.name))
                                            for item in dataclasses.fields(value)
                                            if hasattr(value, item.name)})
    if isinstance(value, MappingProxyType):
        return ("proxy", [(key, _to_host(item)) for key, item in value.items()])
    if isinstance(value, Mapping):
        return ("dict", type(value), [(key, _to_host(item)) for key, item in value.items()])
    if isinstance(value, (list, tuple)):
        return ("seq", type(value), [_to_host(item) for item in value])
    return ("value", copy.deepcopy(value))


def _from_host(stored):
    """A private copy of a stored snapshot, device arrays on this thread's device."""
    kind = stored[0]
    if kind == "device":
        return _cupy().array(stored[1], order="K")
    if kind == "host":
        return stored[1].copy(order="K")
    if kind == "dataclass":
        # Rebuilt field by field, without running __init__/__post_init__
        # again: the copy is the object the build returned, not a new one.
        made = object.__new__(stored[1])
        for name, item in stored[2].items():
            object.__setattr__(made, name, _from_host(item))
        return made
    if kind == "proxy":
        return MappingProxyType({key: _from_host(item) for key, item in stored[1]})
    if kind == "dict":
        made = {key: _from_host(item) for key, item in stored[2]}
        return made if stored[1] is dict else stored[1](made)
    if kind == "seq":
        items = [_from_host(item) for item in stored[2]]
        return items if stored[1] is list else stored[1](items)
    return copy.deepcopy(stored[1])


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class HorizontalBank:
    """Mapped forcing times of one start, built once for ``consumers`` preparations."""

    def __init__(self, directory, consumers: int, *, label: str = ""):
        self.directory = Path(directory)
        self.consumers = int(consumers)
        self.label = label
        self.directory.mkdir(parents=True, exist_ok=True)

    def environment(self) -> dict:
        return {ENV_HORIZONTAL: json.dumps({"directory": str(self.directory),
                                            "consumers": self.consumers, "label": self.label})}

    def _note(self, **row):
        line = (json.dumps({"pid": os.getpid(), **row}, sort_keys=True) + "\n").encode()
        descriptor = os.open(self.directory / "receipt.jsonl", os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o644)
        try:
            os.write(descriptor, line)
        finally:
            os.close(descriptor)

    def _took(self, name, data):
        """Count this consumer; the last one removes the stored copy."""
        took = self.directory / f"{name}.took"
        descriptor = os.open(took, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o644)
        try:
            os.write(descriptor, b"x")
        finally:
            os.close(descriptor)
        if took.stat().st_size >= self.consumers:
            try:
                data.unlink()
            except FileNotFoundError:
                pass

    def take(self, key, build):
        """``build()``'s mapped snapshot for ``key``, built by the first claimant only."""
        name = hashlib.sha256(repr(key).encode()).hexdigest()[:32]
        claim, data = self.directory / f"{name}.claim", self.directory / f"{name}.pkl"
        failed = self.directory / f"{name}.failed"
        try:
            descriptor = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return self._follow(key, name, claim, data, failed, build)
        try:
            os.write(descriptor, str(os.getpid()).encode())
        finally:
            os.close(descriptor)
        started = time.perf_counter()
        try:
            value = build()
            seconds = time.perf_counter() - started
            # Copied before this caller's own stages can touch it.
            copied = time.perf_counter()
            pending = self.directory / f"{name}.pending-{os.getpid()}"
            with open(pending, "wb") as stream:
                pickle.dump((_to_host(value), seconds), stream, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(pending, data)
        except BaseException:
            failed.touch()
            raise
        self._note(role="built", key=repr(key), seconds=round(seconds, 3),
                   copy_seconds=round(time.perf_counter() - copied, 3))
        self._took(name, data)
        return value

    def _follow(self, key, name, claim, data, failed, build):
        waited = time.perf_counter()
        delay = 0.02
        while not data.exists():
            leader = None
            try:
                leader = int(claim.read_text() or 0)
            except (OSError, ValueError):
                pass
            gone = leader is not None and leader > 0 and not _alive(leader)
            if failed.exists() or gone or time.perf_counter() - waited > WAIT_LIMIT_SECONDS:
                # Every member builds its own, as it did before.
                self._note(role="fallback", key=repr(key))
                return build()
            time.sleep(delay)
            delay = min(delay * 1.5, 0.5)
        copied = time.perf_counter()
        try:
            with open(data, "rb") as stream:
                stored, seconds = pickle.load(stream)
        except FileNotFoundError:
            # Removed by the last consumer between the look and the read:
            # this caller asked twice; it builds its own.
            self._note(role="fallback", key=repr(key))
            return build()
        value = _from_host(stored)
        self._note(role="reused", key=repr(key), seconds_not_repeated=round(seconds, 3),
                   wait_seconds=round(copied - waited, 3),
                   copy_seconds=round(time.perf_counter() - copied, 3))
        self._took(name, data)
        return value

    def receipt(self):
        built = reused = fallbacks = 0
        totals = {"seconds": 0.0, "seconds_not_repeated": 0.0, "wait_seconds": 0.0, "copy_seconds": 0.0}
        try:
            lines = (self.directory / "receipt.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            built += row.get("role") == "built"
            reused += row.get("role") == "reused"
            fallbacks += row.get("role") == "fallback"
            for name in totals:
                totals[name] += float(row.get(name) or 0.0)
        return {"consumers": self.consumers, "built": built, "reused": reused, "fallbacks": fallbacks,
                "horizontal_seconds_built": round(totals["seconds"], 3),
                "horizontal_seconds_not_repeated": round(totals["seconds_not_repeated"], 3),
                "wait_seconds": round(totals["wait_seconds"], 3),
                "copy_seconds": round(totals["copy_seconds"], 3)}


def current() -> HorizontalBank | None:
    bank = _CURRENT.get()
    if bank is None or bank.consumers < 2 or not enabled():
        return None
    return bank


@contextmanager
def bound(bank: HorizontalBank | None):
    """Bind ``bank`` for this thread's (context's) preparation."""
    token = _CURRENT.set(bank)
    try:
        yield bank
    finally:
        _CURRENT.reset(token)


def child_environment() -> dict:
    """The door's bindings for a preparation this thread relaunches as a child."""
    environment = {}
    bank = current()
    if bank is not None:
        environment.update(bank.environment())
    from woof.mapped_composition import _SHARED_COMPOSITION
    binding = _SHARED_COMPOSITION.get()
    if binding is not None and binding[1] is not None:
        environment[ENV_COMPOSITION] = json.dumps({"source_key": binding[0], "bank": str(binding[1])})
    return environment


@contextmanager
def inherited_bindings():
    """In a relaunched preparation: the bindings its door named (none: nothing)."""
    with ExitStack() as stack:
        composition = os.environ.get(ENV_COMPOSITION)
        if composition:
            from woof.mapped_composition import _SHARED_COMPOSITION, shared_composition_source
            if _SHARED_COMPOSITION.get() is None:
                row = json.loads(composition)
                stack.enter_context(shared_composition_source(row["source_key"], row["bank"]))
        horizontal = os.environ.get(ENV_HORIZONTAL)
        if horizontal and _CURRENT.get() is None:
            row = json.loads(horizontal)
            stack.enter_context(bound(HorizontalBank(row["directory"], row["consumers"],
                                                     label=row.get("label", ""))))
        yield


__all__ = ["HorizontalBank", "bound", "child_environment", "current", "enabled", "inherited_bindings"]
