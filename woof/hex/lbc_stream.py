"""Atomic per-hour producer receipts and checked, ordered consumer admission."""
from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import threading
import time

FORMAT = "%Y-%m-%d_%H:%M:%S"
SERIES = "gpuwm-hex.lbc-series/v1"
READY = "gpuwm-hex.lbc.hour/v1"


def file_name(valid_time):
    return f"lbc.{valid_time.replace(':', '.')}.nc"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, document):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(document, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


# THE WAIT THIS REMOVES (3 h hrrrv5 forecast, 129,042-cell 3 km limited area, 32 GB card, 16 Dec 2026):
# every admission hashed its whole boundary file on the forecast thread, and the same hour was hashed again by each
# consumer that admitted it (the two initial_paths callers, then LATEST_BEFORE): seven SHA-256 passes over 732 MB files
# held the forecast thread about 9 s while the card waited.  A receipt is now checked once per process for one state of
# its two files (size, mtime_ns, inode and device of the receipt and of the data file, the identity the torn-file check
# below already uses); a later admission of the same receipt reuses that check while both files are unchanged, and
# re-checks in full otherwise.  verify_ahead checks the series' ready hours on background threads, so the forecast
# thread finds them checked.  A background check that fails records nothing: the admission checks again on the forecast
# thread and refuses by name as before.  The same files are admitted, so no output word can change.
# WOOF_HEX_LBC_VERIFY_AHEAD=0 restores the check on every admission, on the forecast thread.
VERIFY_AHEAD_ENVIRONMENT = "WOOF_HEX_LBC_VERIFY_AHEAD"
_VERIFIED_LOCK = threading.Lock()
_VERIFIED: dict = {}
_VERIFYING: dict = {}
_VERIFY_SLOTS = threading.BoundedSemaphore(4)


def verify_ahead_enabled():
    return os.environ.get(VERIFY_AHEAD_ENVIRONMENT, "1").strip().lower() not in ("0", "off", "false", "no")


def _identity(path):
    status = os.lstat(path)
    return (status.st_size, status.st_mtime_ns, status.st_ino, status.st_dev)


def checked_marker(path, *, schema, valid_time=None):
    """Never admit a partial file, a moved receipt or changed complete bytes."""
    path = Path(path)
    if not verify_ahead_enabled():
        return _checked_marker(path, schema=schema, valid_time=valid_time)[0]
    with _VERIFIED_LOCK:
        pending = _VERIFYING.get(os.path.abspath(path))
    if pending is not None:
        pending.wait()
    return _checked_marker_once(path, schema=schema, valid_time=valid_time)


def _checked_marker_once(path, *, schema, valid_time):
    try:
        key = (os.path.abspath(path), _identity(path), schema, valid_time)
    except OSError:
        key = None
    verified = None
    if key is not None:
        with _VERIFIED_LOCK:
            verified = _VERIFIED.get(key)
    data, identity = _checked_marker(path, schema=schema, valid_time=valid_time, verified=verified)
    if key is not None and identity != verified:
        try:
            unchanged = _identity(path) == key[1]
        except OSError:
            unchanged = False
        if unchanged:
            with _VERIFIED_LOCK:
                _VERIFIED[key] = identity
    return data


def _verify_one(marker, valid_time, done):
    try:
        with _VERIFY_SLOTS:
            _checked_marker_once(marker, schema=READY, valid_time=valid_time)
    except Exception:  # noqa: BLE001 -- the admission checks again on the forecast thread and refuses by name
        pass
    finally:
        with _VERIFIED_LOCK:
            if _VERIFYING.get(os.path.abspath(marker)) is done:
                del _VERIFYING[os.path.abspath(marker)]
        done.set()


def verify_ahead(directory):
    """Check every ready hour of ``directory``'s boundary series on background threads (see VERIFY_AHEAD_ENVIRONMENT).

    Hours whose receipt is not written yet are left to the admission that waits for them.  Returns at once."""
    if not verify_ahead_enabled():
        return
    try:
        document = series_document(directory)
    except (OSError, ValueError):
        return
    if document is None:
        return
    directory = Path(directory)
    for valid_time in document["valid_times"]:
        marker = directory / (file_name(valid_time) + ".ready.json")
        try:
            if not marker.is_file():
                continue
            key = (os.path.abspath(marker), _identity(marker), READY, valid_time)
        except OSError:
            continue
        with _VERIFIED_LOCK:
            if key in _VERIFIED or key[0] in _VERIFYING:
                continue
            done = threading.Event()
            _VERIFYING[key[0]] = done
        threading.Thread(target=_verify_one, args=(marker, valid_time, done), name="hex-lbc-verify",
                         daemon=True).start()


def _checked_marker(path, *, schema, valid_time=None, verified=None):
    """The receipt's checks; ``verified``: the data file's identity when this receipt's hash was checked before
    (checked_marker), so an unchanged file is not hashed again.  Returns the data path and its identity."""
    document = json.loads(path.read_text())
    data = Path(document["path"])
    if not data.is_absolute():
        data = path.parent / data
    if data.resolve().parent != path.resolve().parent or data.is_symlink():
        raise ValueError(f"{path}: receipt escapes its producer directory; refuses unrelated input")
    if document.get("schema") != schema:
        raise ValueError(f"{path}: wrong ready schema; partial input cannot be admitted")
    if valid_time is not None and document.get("valid_time") != valid_time:
        raise ValueError(f"{path}: wrong valid_time; admitting it would drive the wrong interval")
    before = data.stat()
    if verified is not None:
        try:
            if _identity(data) == verified and before.st_size == document.get("bytes"):
                return data, verified
        except OSError:
            pass
    if before.st_size != document.get("bytes") or sha256(data) != document.get("sha256"):
        raise ValueError(f"{path}: complete-file hash mismatch; admitting changed bytes would change the forecast")
    after = data.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError(f"{path}: input changed during admission; refuses a torn file")
    return data, (after.st_size, after.st_mtime_ns, after.st_ino, after.st_dev)


def series_document(directory):
    path = Path(directory) / "lbc-series.json"
    if not path.exists():
        return None
    document = json.loads(path.read_text())
    times = document.get("valid_times", [])
    if document.get("schema") != SERIES or len(times) < 2:
        raise ValueError(f"{path}: invalid boundary schedule; refuses an unbounded or empty series")
    moments = [datetime.strptime(item, FORMAT) for item in times]
    interval = document.get('interval_seconds', 3600)
    if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
        raise ValueError(f"{path}: boundary interval_seconds must be a positive integer")
    if any(b - a != timedelta(seconds=interval) for a, b in zip(moments, moments[1:])):
        raise ValueError(f"{path}: boundary schedule differs from its {interval}-second interval; refuses a missing interpolation endpoint")
    return document


def wait_file(directory, valid_time, *, timeout=1800.0, stage="linger.lbc_hour"):
    from . import time_ledger
    directory = Path(directory)
    path = directory / file_name(valid_time)
    marker = path.with_name(path.name + ".ready.json")
    started = time.monotonic()
    waiting = False
    try:
        while not marker.is_file():
            failure = directory / "lbc-failed.json"
            if failure.is_file():
                raise ValueError(f"boundary producer failed: {failure.read_text()}; refuses frozen boundaries")
            if not waiting:
                waiting = True
                import sys
                print(f"forecast: waiting for complete boundary {valid_time}: {marker}",file=sys.stderr,flush=True)
                time_ledger.emit(stage, "begin", attrs={"valid_time": valid_time, "marker": str(marker),
                                                       "reason": "missing_lbc_hour"})
            if time.monotonic() - started >= timeout:
                raise ValueError(f"missing_lbc_hour {valid_time}: timed out waiting for {marker}; refuses frozen boundaries")
            time.sleep(0.05)
        admitted = checked_marker(marker, schema=READY, valid_time=valid_time)
        if admitted != path:
            raise ValueError(f"{marker}: file name differs from the scheduled endpoint")
        verify_ahead(directory)
        return admitted
    finally:
        if waiting:
            import sys
            print(f"forecast: boundary wait ended for {valid_time} after {time.monotonic()-started:.3f} s",file=sys.stderr,flush=True)
            time_ledger.emit(stage, "end", attrs={"valid_time": valid_time, "marker": str(marker)})


def initial_paths(directory):
    # Native stepping changes into the output directory before opening
    # the first boundary pair. Keep the original input location for
    # that pair and for later arrivals in the same directory.
    directory = Path(directory).absolute()
    document = series_document(directory)
    if document is None:
        return sorted(directory.glob("lbc.*.nc"))
    from .lbc import read_lbc_valid_time
    verify_ahead(directory)
    paths = [wait_file(directory, item, stage="prep.lbc.wait") for item in document["valid_times"][:2]]
    for item, path in zip(document["valid_times"], paths):
        if read_lbc_valid_time(path) != datetime.strptime(item, FORMAT):
            raise ValueError(f"{path}: xtime differs from its ready marker; refuses wrong-time forcing")
    return paths


def wait_series(directory, *, timeout=3600.0):
    """Every scheduled boundary file of ``directory`` checked and complete, in order (a caller outside the forecast,
    e.g. a site worker's door, that must not read a file the background producer is still writing).

    Each hour is admitted only by its ready receipt (size and sha256 of the finished file); a producer failure
    (``lbc-failed.json``) or the timeout refuses by name. A folder with no schedule (``lbc-series.json``) is a
    finished set from a foreground ``lbc`` run and its files are returned as they are.
    A folder that is not there, or holds no schedule and no boundary file, is refused: until 0.7.15 it came back as an
    empty set, exit 0, and a script that waits before it starts a run was told its boundaries were ready.
    THE BREAKAGE THIS PREVENTS (site RRFS door on hex 0.7.0, 27 Nov 2026): init returns after the first two boundary
    hours and writes the rest in the background; a door that checked every hour at once refused a healthy run, and
    one that checked only that each file existed and was not empty would have read a file still being written."""

    directory = Path(directory)
    document = series_document(directory)
    if document is None:
        found = sorted(directory.glob("lbc.*.nc"))
        if not found:
            raise FileNotFoundError(
                f"{directory} holds no boundary files (lbc.*.nc) and no lbc-series.json: nothing here is being waited for"
                if directory.is_dir() else f"{directory} is not a folder; name the folder `woof hex lbc` wrote")
        return found
    deadline = time.monotonic() + float(timeout)
    paths = []
    for valid_time in document["valid_times"]:
        left = max(0.0, deadline - time.monotonic())
        paths.append(wait_file(directory, valid_time, timeout=left, stage="door.lbc.wait"))
    return paths


def add_lbc_wait_parser(commands):
    parser = commands.add_parser(
        "lbc-wait",
        help="wait until every scheduled boundary file of a run's lbc folder is complete (ready receipts checked)",
        description=("Wait for a regional run's background boundary producer: return once every hour in "
                     "lbc-series.json has its checked ready receipt, in order. Exit 1, naming the cause, if the "
                     "producer failed or the timeout passed. A folder written by a foreground lbc run is returned "
                     "as it is."))
    parser.add_argument("lbc_dir", type=Path, metavar="LBC_DIR")
    parser.add_argument("--timeout", type=float, default=3600.0, metavar="SECONDS",
                        help="the whole wait's bound (default 3600)")
    parser.set_defaults(handler=_lbc_wait)


def _lbc_wait(arguments):
    import sys
    try:
        paths = wait_series(arguments.lbc_dir, timeout=arguments.timeout)
    except (ValueError, OSError) as error:
        print(f"woof hex lbc-wait: {error}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps({"lbc_dir": str(arguments.lbc_dir), "files": [str(p) for p in paths]}), flush=True)
    return 0
