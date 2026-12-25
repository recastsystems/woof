"""Bounded transfer of one existing, manifest-committed remote WRF frame.

This is a byte transport. No model, forcing, NetCDF rewrite or field extraction
is performed here. The consumer uses the existing native WRF reader.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import subprocess
import sys
import threading
import time

from woof.remote_artifact_cache import _hash as _file_sha

SCHEMA = "gpuwm.remote-artifacts.v1"
OUTPUT_SET_SCHEMA = "arwen.committed-output-set.v1"
INDEX_SCHEMA = "gpuwm.remote-artifact-index.v1"
MAX_INDEX_PAGE = 256
#: The frame cache's target size.  One frame larger than a quarter of it raises it to four of that frame.
MAX_CACHE = 2 * 1024 * 1024 * 1024
#: Room left on the receiving disk beside the file a transfer writes.
DISK_MARGIN = 256 * 1024 * 1024
MAX_EVENTS = 64 * 1024 * 1024
MAX_LINE = 128 * 1024
MAX_RECORDS = 100_000
HEX = re.compile(r"[0-9a-f]{64}\Z")
#: The run event saying the renderer had no map assets
#: (``woof.render.BASEMAP_MISSING_CODE``), spelled here because this module
#: stays off the render stack; a test holds the two equal.
RENDER_BASEMAP_MISSING = "render_basemap_missing"


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _timestamp(value):
    if not isinstance(value, str):
        raise ValueError("remote artifact identity lacks a UTC timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00").replace("_", "T", 1))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def _domain(value):
    if type(value) is not int or not 1 <= value <= 999:
        raise ValueError("artifact domain must be an integer between 1 and 999")
    return value


def _inside(value, root, *, file=True):
    if not isinstance(value, str) or any(ord(c) < 32 for c in value):
        raise ValueError("artifact authority needs an absolute regular-file path")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("artifact authority needs an absolute path without traversal")
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise ValueError("artifact authority is outside this job's output tree") from None
    current = root
    if current.is_symlink():
        raise ValueError("artifact output tree must not be a symlink")
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError("artifact authority must not traverse a symlink")
    path = path.resolve(strict=True)
    if not path.is_relative_to(root) or (file and not path.is_file()):
        raise ValueError("artifact authority is not a regular file in this job")
    return path


def _raw(path, maximum):
    with path.open("rb") as stream:
        payload = stream.read(maximum + 1)
    if len(payload) > maximum:
        raise ValueError(f"Artifact metadata '{path.name}' exceeds its {maximum}-byte limit")
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError(f"Artifact metadata '{path.name}' needs a JSON object")
    return value, payload


def _stamp(path):
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _authority(path, payload, *, sequence=None):
    value = {"remote_path": str(path), "sha256": _sha(payload), "utf8": payload.decode("utf-8")}
    if sequence is not None:
        value["sequence"] = sequence
    return value


def _resolved_authority(manifest, root, started):
    """Read the native config receipt near the start, without scanning outputs."""
    path = _inside(manifest.get("events_path"), root)
    scanned, previous = 0, 0
    with path.open("rb") as stream:
        for _ in range(64):
            line = stream.readline(MAX_LINE + 1)
            if not line or not line.endswith(b"\n"):
                return None
            scanned += len(line)
            if len(line) > MAX_LINE or scanned > 1024 * 1024:
                raise ValueError("Native producer configuration receipt exceeds its bounded scan")
            event = json.loads(line)
            if (not isinstance(event, dict) or event.get("schema_version") != "gpuwm.run-plan.event.v1"
                    or type(event.get("sequence")) is not int or event["sequence"] <= previous):
                raise ValueError("Native producer configuration event identity or sequence is invalid")
            previous = event["sequence"]
            if event.get("event") == "resolved_plan":
                if (type(event.get("emitted_unix_ms")) is not int
                        or event["emitted_unix_ms"] + CLOCK_CORRECTION_MS < started):
                    raise ValueError("Native producer configuration receipt predates this run")
                return event, _authority(path, line, sequence=event["sequence"])
    raise ValueError("Native producer configuration receipt was not published within its bounded event prefix")


def run_root(record):
    """The folder this job's run writes into, which is not the folder above it.

    A remote job is given an output directory and the run claims a stamped
    folder inside it, exactly as a local run does. Every reader of a job's
    artifacts asks this one function, so a manifest, a chain pointer and a
    committed frame are all resolved against the same tree.
    """
    return Path(record.get("run_root") or record["outdir"])


def _hosted_producer(record, state, outer):
    """Follow only the native chain pointer, with exact saved-config linkage."""
    root, parent_path, parent, parent_bytes, parent_started = outer
    if parent.get("route") != "prepared":
        return (*outer, None)
    pointer = root / "chain" / "latest-run.txt"
    if not pointer.exists():
        return (*outer, None)
    pointer = _inside(str(pointer), root)
    with pointer.open("rb") as stream:
        pointer_bytes = stream.read(257)
    from woof.run_stamp import is_run_folder
    name = pointer_bytes.decode("utf-8").strip()
    if (len(pointer_bytes) > 256 or not name or "/" in name or "\\" in name
            or not is_run_folder(name) or any(ord(c) < 32 for c in name)):
        raise ValueError("Native chain pointer does not name one owned stamped run")
    producer_root = _inside(str(pointer.parent / name), root, file=False)
    if not producer_root.is_dir():
        raise ValueError("Native chain pointer does not name a run directory")
    path = producer_root / "run-manifest.json"
    if not path.exists():
        return (*outer, None)  # The chain publishes its pointer before its manifest.
    path = _inside(str(path), producer_root)
    producer, payload = _raw(path, 48 * 1024)
    started = _timestamp(producer.get("started_at_utc"))
    config_path = _inside(record.get("snapshot_config"), Path(record["snapshot_config"]).parent)
    if config_path.stat().st_size > 128 * 1024:
        raise ValueError("Native producer saved configuration exceeds its metadata byte limit")
    config_hash = _file_sha(config_path)
    if (config_hash != record.get("snapshot_sha256")
            or producer.get("schema") != "gpuwm.run-manifest.v1"
            or producer.get("run_dir") != str(producer_root) or producer.get("outputs_dir") != str(producer_root)
            or producer.get("pid") != parent["pid"]
            or producer.get("plan_source") != "woof go " + str(config_path)
            or not HEX.fullmatch(str(producer.get("plan_sha256", "")))
            or not isinstance(producer.get("run_id"), str) or not producer["run_id"]
            or producer["run_id"] == parent["run_id"]
            or started + CLOCK_CORRECTION_MS < parent_started
            or (state.get("ended_at")
                and started > _timestamp(state["ended_at"]) + CLOCK_CORRECTION_MS)):
        raise ValueError("Native chain producer does not match this job's saved configuration, process and time")
    parent_resolved = _resolved_authority(parent, root, parent_started)
    producer_resolved = _resolved_authority(producer, producer_root, started)
    if parent_resolved is None or producer_resolved is None:
        return (*outer, None)
    for resolved, _raw_receipt in (parent_resolved, producer_resolved):
        if resolved.get("config_source") != str(config_path) or resolved.get("config_sha256") != config_hash:
            raise ValueError("Native chain configuration receipts disagree with this job's exact saved config")
    if parent_resolved[0]["emitted_unix_ms"] > started:
        raise ValueError("Native chain producer started before the parent resolved its configuration")
    with pointer.open("rb") as stream:
        pointer_after = stream.read(257)
    if pointer_after != pointer_bytes:
        raise ValueError("Native chain pointer changed during producer attachment; refresh this job")
    binding = {"schema": "gpuwm.remote-producer-binding.v1",
               "parent_manifest": _authority(parent_path, parent_bytes),
               "chain_pointer": _authority(pointer, pointer_bytes),
               "parent_resolved": parent_resolved[1], "producer_resolved": producer_resolved[1]}
    return producer_root, path, producer, payload, started, binding


# How long a watcher may wait for a wrapper that has already reaped its runner.
# The wrapper's cleanup ladder is three three-second stages plus a one-second
# child wait, but every pass of each stage also walks /proc for the job's
# processes, and on a loaded node with thousands of processes one walk takes a
# second or more: the 15 s this replaced covered only the ten-second
# arithmetic, and a wrapper still finishing its ladder would have been taken
# for one that never settles. It is the stop door's bound
# (woof.remote_worker.STOP_CONFIRM_SECONDS), which waits on the same ladder.
# Measured as the interval between the runner's last instruction and the
# wrapper's publication of result.json, on one Linux x86-64 host under
# CPython 3.14, six runs each: 0.092-0.115 s when the runner simply exits, and
# 6.375-6.477 s when it leaves an owned descendant that ignores SIGINT and
# SIGTERM, which is the case the ladder exists for; 6.7-7.2 s for that case
# at load 55-86 on 20 cores. That measurement runs on the real clock in
# tests/test_remote_completion_transition.py, with a third case whose walks
# take 2 s each (over 16 s); every other test there fakes the clock, so this
# budget is observed rather than asserted.
COMPLETION_SECONDS = 60.0
COMPLETION_POLL_SECONDS = 2.0

# A job's record, its wrapper, its runner's manifest, its event stream and its
# result are stamped from CLOCK_REALTIME by different processes at different
# moments. A desktop steps its wall clock back by a second or two whenever it
# resynchronises, and every interval between two of those stamps is long enough
# to be straddled by one, so an ordering read inside that window is not evidence
# of anything and may not refuse a live job. Every wall-clock ordering below
# therefore carries this window, and none of them carries it alone: outside it
# each still refuses, and what binds these records to one job is the per-job
# token, the process identity and the recorded digests, which no clock moves.
# The basis is the widest routine correction, not the smallest one observed.
CLOCK_CORRECTION_MS = 5000


class ProducerCompletionPending(ValueError):
    """Verified exited producer; its owning wrapper has not settled yet.

    This is permission to revalidate, never permission to consume artifacts.
    """
    def __init__(self, evidence):
        self.evidence = evidence
        super().__init__("Owned producer completed; waiting for its wrapper's terminal result")


class ProducerCompletionCancelled(ValueError):
    """This job's own stop request, or its watcher's shutdown, ended the wait.

    A cancelled wait is not a failed one: the watcher writes a non-terminal
    receipt so the next ensure() relaunches it instead of refusing forever.
    """


class ProducerCompletionUnprovable(ValueError):
    """This job's runner-exit window cannot be proved, and never will be.

    Raised when the proof itself is unavailable rather than contradicted: the
    runner exited before its wrapper recorded a receipt, or this platform
    lacks the process handles the window is proved with. Nothing is published
    and no completion privilege is granted, exactly as for any other refusal
    here.

    It is its own type because it is not a job failure. Both messages send the
    reader to the same way out, retrieving this job's frames once it reports a
    terminal state, and a watcher that answered this with a terminal done
    receipt closed that way out: ensure() refuses to relaunch a done watcher,
    so the gallery and the background map preparation stayed shut for the life
    of the job. A watcher therefore keeps such a job pending and re-examines
    it on its ordinary interval.

    The wait needs no deadline of its own. This window exists only while the
    durable status reads "running", and that state is derived from the
    wrapper's own live process identity and inherited token on every read: it
    ends when the wrapper publishes its terminal result (measured at
    0.092-6.477 s in tests/test_remote_completion_transition.py) or when the
    wrapper is gone, which reads as lost or ownership_mismatch and is refused
    terminally by the ordinary ownership refusal.
    """


def _proof_lost(error):
    """Evidence a wait already hashed is gone: the ordinary changed-evidence failure."""
    return ValueError("Producer completion proof already hashed by this wait is no longer "
                      "available: " + str(error))


class CompletionWait:
    """One background watcher's ProducerCompletionPending transition.

    Held across the polls of a single worker loop. ``clock`` is the calling
    module's ``time``, so a worker's own monotonic clock and sleep remain the
    ones the loop uses. Every deadline is monotonic: a wall-clock jump can
    neither extend nor expire the budget.
    """

    def __init__(self, workspace, job, cancel=None, clock=time):
        self.workspace, self.job, self.cancel, self.clock = workspace, job, cancel, clock
        self.evidence = self.deadline = None
        self.unproven = False
        self.attempt_started = clock.monotonic()

    @property
    def waiting(self):
        return self.evidence is not None or self.unproven

    def check(self):
        if self.cancel is not None and self.cancel.is_set():
            raise ProducerCompletionCancelled("Producer completion preparation cancelled")
        if self.deadline is not None and self.clock.monotonic() >= self.deadline:
            raise ValueError("Producer completion deadline expired before wrapper settlement")

    def begin(self):
        self.unproven = False
        self.attempt_started = self.clock.monotonic()

    def due(self, interval=COMPLETION_POLL_SECONDS):
        """A waiting job is re-validated on its own interval, not every pass."""
        return not self.waiting or self.clock.monotonic() >= self.attempt_started + interval

    def pending(self, error):
        if self.evidence is None:
            self.evidence = error.evidence
            self.deadline = self.attempt_started + COMPLETION_SECONDS
        elif error.evidence != self.evidence:
            raise ValueError("Producer completion evidence changed while awaiting its wrapper")
        self.check()

    def unprovable(self, error):
        """Hold a job whose runner-exit window cannot be proved.

        There is no evidence to hold and nothing to revalidate against, so the
        pass keeps only the waiting pace: a workspace loop re-examines this job
        on the completion interval instead of on every pass, and the rest of
        the workspace keeps its own. The mark lives for exactly one pass;
        begin() clears it, so a job that stops raising this stops being paced.

        A wait that already hashed its proof is the other case entirely, and
        this is where the two are separated: proof this wait has held cannot
        become a reason to keep waiting, so its loss is raised as the ordinary
        changed-evidence failure and stays terminal.
        """
        if self.evidence is not None:
            raise _proof_lost(error)
        self.unproven = True

    def validate(self, record, state, bound, commits):
        self.check()
        if self.evidence is None:
            return
        from woof import remote_worker as rw
        directory = rw._directory(self.workspace, self.job)
        if state["state"] != "completed":
            raise ValueError("Producer completion wrapper did not settle successfully")
        try:
            current = _completion_evidence(record, state, bound, directory, commits=commits)
        except ProducerCompletionUnprovable as vanished:
            raise _proof_lost(vanished) from vanished
        if current != self.evidence:
            raise ValueError("Producer completion evidence changed before terminal settlement")
        self.check()
        self.evidence = self.deadline = None

    def wait(self, default):
        """Sleep at most to the deadline, and wake immediately on cancellation."""
        self.check()
        delay = default
        if self.deadline is not None:
            delay = min(delay, max(0.0, self.deadline - self.clock.monotonic()))
        if self.cancel is None:
            self.clock.sleep(delay)
        else:
            self.cancel.wait(delay)
        return delay


def cancel_on_shutdown(numbers=None):
    """Give a detached watcher a graceful stop instead of a mid-validation death.

    A watcher holds a preparation lease and writes the receipt the operator
    reads. Dying on SIGTERM inside a validation leaves that receipt stale; a
    cancelled wait writes a non-terminal one that ensure() will relaunch.
    """
    import signal
    event = threading.Event()
    for number in numbers if numbers is not None else (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(number, lambda *_: event.set())
        except (ValueError, OSError, AttributeError):
            # Not the main thread, or a platform without this signal: the
            # watcher keeps its previous, ungraceful stop.
            pass
    return event


def _completion_platform():
    """Name the platform breakage before any attribute is reached for it."""
    import select
    if not (hasattr(os, "pidfd_open") and hasattr(os, "getuid") and hasattr(select, "poll")):
        raise ProducerCompletionUnprovable(
            "Producer completion needs Linux pidfd process handles and POSIX file ownership "
            "for safe job ownership; on this platform the runner-exit window cannot be proved, "
            "so retrieve this job's frames after it reports a terminal state")


def _exited(pid):
    """Do not mistake an unreadable /proc identity for an exited process."""
    import select
    try:
        handle = os.pidfd_open(pid, 0)
    except ProcessLookupError:
        return True
    try:
        poll = select.poll()
        poll.register(handle, select.POLLIN)
        return bool(poll.poll(0))
    finally:
        os.close(handle)


def _completion_evidence(record, state, bound, directory, *, commits=None):
    """Re-read the entire completion proof, including on terminal settlement.

    Only small authorities are hashed. Committed WRF files retain the native
    reader's device/inode/size/mtime/ctime identity; they are never decoded or
    rehashed by this metadata watcher. All scans retain the existing bounds.
    """
    from woof import remote_worker as rw
    _completion_platform()
    if bound is None or state["state"] not in {"running", "completed"}:
        raise ValueError("Producer completion lost its bound run or successful wrapper state")
    if rw._directory(directory.parent.parent, record["id"]) != directory:
        raise ValueError("Producer completion job directory changed")
    tracked, evidence = [], []

    def track(path, root):
        path = _inside(str(path), root)
        stamp = _stamp(path)
        if path.stat().st_uid != os.getuid():
            raise ValueError("Producer completion authority is not owned by this account")
        tracked.append((path, root, stamp))
        evidence.append((str(path), stamp))
        return path, stamp

    def metadata(path, root, maximum=rw.MAX_BYTES):
        path, _ = track(path, root)
        payload = rw._read(path, maximum)
        evidence.append(_sha(payload))
        return payload

    job_bytes = metadata(directory / "job.json", directory)
    saved = json.loads(job_bytes)
    if saved != record or rw._record(directory) != record:
        raise ValueError("Producer completion job/source ownership record changed")
    owner = json.loads(metadata(directory / "started.json", directory))
    receipt = directory / "runner.json"
    if not receipt.exists() and not receipt.is_symlink():
        raise ProducerCompletionUnprovable(
            "Producer completion has no runner receipt: this job's runner exited before its "
            "wrapper recorded one, which is a completion race and not tampering; the ordinary "
            "refusal applies, so retrieve this job's frames once it reports a terminal state")
    runner = json.loads(metadata(receipt, directory))
    identity = owner["identity"]
    if (owner.get("token") != record["token"] or runner.get("token") != record["token"]
            or runner.get("job_sha256") != _sha(job_bytes)
            or runner.get("owner") != identity or runner["identity"]["pid"] != bound[2]["pid"]
            or runner["identity"]["uid"] != os.getuid()
            or identity["uid"] != os.getuid() or identity["pid"] == bound[2]["pid"]
            or runner["identity"]["boot_id"] != identity["boot_id"]
            or _timestamp(owner["started_at"]) + CLOCK_CORRECTION_MS < _timestamp(record["created_at"])):
        raise ValueError("Producer completion runner/wrapper ownership disagrees with this job")

    def ownership():
        actual = rw._process(identity["pid"])
        if actual is not None and (actual != identity or not rw._has_token(identity["pid"], record["token"])
                                   or rw._process(identity["pid"]) != identity):
            raise ValueError("Producer completion wrapper ownership changed")
        if actual is None and not _exited(identity["pid"]):
            raise ValueError("Cannot verify producer completion wrapper identity")
        # A live process (including a reused PID) never becomes a retry.
        if not _exited(runner["identity"]["pid"]):
            raise ValueError("Producer completion runner process is still live or has conflicting ownership")
        stop = directory / "stop.json"
        if stop.exists() or stop.is_symlink():
            marker, _ = _raw(_inside(str(stop), directory), rw.MAX_BYTES)
            if marker.get("token") != record["token"]:
                raise ValueError("Producer completion cancellation ownership disagrees with this job")
            raise ProducerCompletionCancelled("Producer completion cancelled by this job's stop request")
        result = directory / "result.json"
        ended = None
        if result.exists() or result.is_symlink():
            ended, _ = _raw(_inside(str(result), directory), rw.MAX_BYTES)
            if (ended.get("token") != record["token"] or ended.get("state") != "completed"
                    or type(ended.get("exit_code")) is not int or ended["exit_code"] != 0 or ended.get("error")):
                raise ValueError("Producer completion wrapper did not publish a successful owned result")
        if ended is None and (actual is None or state["state"] == "completed"):
            raise ValueError("Producer completion lost wrapper ownership or its terminal result")
        return ended

    initial_result = ownership()
    inputs = directory / "inputs"
    for name, digest in record["snapshot_inputs"].items():
        if _sha(metadata(inputs / name, inputs)) != digest:
            raise ValueError("Producer completion saved input identity changed")
    # The saved snapshot is the document the run loads, so its own recorded
    # digest binds it. The source file's config_sha256 describes a different
    # file and differs on every route that re-emits the configuration.
    documents = [("snapshot_config", record["snapshot_sha256"])]
    if record.get("snapshot_plan"):
        documents.insert(0, ("snapshot_plan", record["plan_sha256"]))
    for key, digest in documents:
        if _sha(metadata(record[key], inputs)) != digest:
            raise ValueError("Producer completion saved plan/configuration identity changed")

    root, path, manifest, payload, started, binding = bound
    if manifest.get("route") == "prepared" and binding is None:
        raise ValueError("Producer completion lacks its exact hosted producer binding")
    authorities = [(root, path, manifest, payload, started)]
    if binding is not None:
        evidence.append(binding)
        parent = binding["parent_manifest"]
        parent_manifest = json.loads(parent["utf8"])
        authorities.insert(0, (run_root(record), Path(parent["remote_path"]),
                              parent_manifest, parent["utf8"].encode("utf-8"),
                              _timestamp(parent_manifest["started_at_utc"])))
        pointer = binding["chain_pointer"]
        if metadata(pointer["remote_path"], run_root(record), 256) != pointer["utf8"].encode("utf-8"):
            raise ValueError("Producer completion chain pointer changed")
    latest = started
    for root, path, manifest, payload, started in authorities:
        if (metadata(path, root, 48 * 1024) != payload
                or started + CLOCK_CORRECTION_MS < _timestamp(owner["started_at"])):
            raise ValueError("Producer completion manifest identity changed")
        events, stamp = track(manifest["events_path"], root)
        if stamp[2] > MAX_EVENTS:
            raise ValueError("Producer completion events exceed their metadata bound")
        previous, scanned, resolved, last = 0, 0, False, None
        stream_hash, observed = hashlib.sha256(), []
        with events.open("rb") as stream:
            for index, line in enumerate(iter(lambda: stream.readline(MAX_LINE + 1), b"")):
                scanned += len(line)
                if index >= MAX_RECORDS or scanned > MAX_EVENTS or len(line) > MAX_LINE or not line.endswith(b"\n"):
                    raise ValueError("Producer completion events are incomplete or exceed their bound")
                event = json.loads(line)
                if (not isinstance(event, dict) or event.get("schema_version") != "gpuwm.run-plan.event.v1"
                        or type(event.get("sequence")) is not int or event["sequence"] <= previous
                        or type(event.get("emitted_unix_ms")) is not int
                        or event["emitted_unix_ms"] + CLOCK_CORRECTION_MS < started
                        or last is not None and last.get("event") in {"completed", "failed"}):
                    raise ValueError("Producer completion event identity changed or is invalid")
                previous, last = event["sequence"], event
                latest = max(latest, event["emitted_unix_ms"])
                stream_hash.update(line)
                if event.get("event") == "resolved_plan":
                    if (event.get("config_source") != record["snapshot_config"]
                            or event.get("config_sha256") != record["snapshot_sha256"]):
                        raise ValueError("Producer completion resolved source identity changed")
                    resolved = True
                if event.get("event") == "output_committed":
                    _domain(event.get("domain")); _timestamp(event.get("valid_time"))
                    _source, source_stamp = track(event.get("path"), root)
                    if not 0 < source_stamp[2] <= 16 * 1024**3 or event.get("size_bytes", source_stamp[2]) != source_stamp[2]:
                        raise ValueError("Producer completion committed artifact size changed")
                    observed.append((event, _authority(events, line, sequence=previous)))
        if (not resolved or last is None or last.get("event") != "completed"
                or last.get("dry_run") is not False or last.get("run_dir") != str(root)
                or not isinstance(last.get("summary"), dict)):
            raise ValueError("Producer has no bound executed completion event")
        track(last.get("receipt_path"), root)
        evidence.append(stream_hash.hexdigest())
        if root == bound[0] and commits is not None and observed != commits:
            raise ValueError("Producer completion commits changed during preparation")
    # Result publication is the only allowed change, and failure is never a
    # successful settlement. Recheck ownership after the bounded metadata scan.
    result = ownership()
    if initial_result is not None and result != initial_result:
        raise ValueError("Producer completion terminal result changed")
    if result is not None and _timestamp(result["ended_at"]) + CLOCK_CORRECTION_MS < latest:
        raise ValueError("Producer completion artifacts postdate the wrapper result")
    for path, root, stamp in tracked:
        if _inside(str(path), root) != path or _stamp(path) != stamp:
            raise ValueError("Producer completion evidence changed during validation")
    return _sha(_encoded(evidence))


def plan_binding(record):
    """The plan identity this job's own route publishes in its run manifest.

    A staged run-plan job records the plan document it launched and the digest
    reviewed for it. A configuration job launches ``woof go <saved config>``
    and the run names that command as its plan source, with a plan digest the
    run computes for itself. Both are a binding; neither is the action word.
    """
    if record.get("action") not in {"start", "resume", "start-plan"}:
        return None
    if record.get("snapshot_plan"):
        return record["snapshot_plan"], record.get("plan_sha256")
    config = record.get("snapshot_config")
    if not isinstance(config, str) or not config:
        return None
    return "woof go " + config, None


def bound_manifest(record, state, *, job_directory=None):
    """Shared native run identity for bounded status and committed frame reads."""
    from woof import remote_worker as rw
    binding = plan_binding(record)
    if binding is None:
        return None
    plan_source, plan_sha256 = binding
    root = run_root(record)
    if not root.is_absolute() or root.is_symlink() or root.resolve() != root:
        raise ValueError("recorded remote output tree changed or is not canonical")
    manifest_path = root / "run-manifest.json"
    if not manifest_path.exists():
        return None
    manifest_path = _inside(str(manifest_path), root)
    manifest, manifest_bytes = _raw(manifest_path, 48 * 1024)
    started = _timestamp(manifest.get("started_at_utc"))
    pid = manifest.get("pid")
    if (manifest.get("schema") != "gpuwm.run-manifest.v1"
            or manifest.get("run_dir") != str(root) or manifest.get("outputs_dir") != str(root)
            or manifest.get("plan_source") != plan_source
            or (manifest.get("plan_sha256") != plan_sha256 if plan_sha256 is not None
                else not HEX.fullmatch(str(manifest.get("plan_sha256", ""))))
            or started + CLOCK_CORRECTION_MS < _timestamp(record["created_at"])
            or type(pid) is not int or pid <= 0
            or not isinstance(manifest.get("run_id"), str) or not manifest["run_id"]):
        raise ValueError("Remote run manifest does not match this job's saved plan, process and output identity")
    missing_token = state["state"] in {"running", "starting"} and not rw._has_token(pid, record["token"])
    if missing_token and (job_directory is None or state["state"] != "running"):
        raise ValueError("Cannot prove the run manifest process belongs to this active remote job")
    if state["state"] in {"ownership_mismatch", "lost"}:
        raise ValueError("Resolve this remote job's process ownership before retrieving its frames")
    if state.get("ended_at") and started > _timestamp(state["ended_at"]) + CLOCK_CORRECTION_MS:
        raise ValueError("Remote manifest was published after this job ended")
    bound = _hosted_producer(record, state, (root, manifest_path, manifest, manifest_bytes, started))
    if missing_token:
        # Opt-in watcher only: all normal artifact readers still refuse. No
        # artifact authority is returned until the wrapper's result is settled.
        raise ProducerCompletionPending(_completion_evidence(record, state, bound, job_directory))
    return bound


def _sequence(value, *, cursor=False):
    if type(value) is not int or not (0 if cursor else 1) <= value < 1 << 63:
        raise ValueError("Artifact sequence must be a positive integer" if not cursor else "Artifact index cursor must be a nonnegative integer")
    return value


def _bounded(value):
    if len(_encoded(value)) > 110 * 1024:
        raise ValueError("Selected committed frame metadata exceeds the bounded SSH response")
    return value


def catalog(request, workspace, *, sequence=None, metadata_only=False):
    """Read the selected durable job's existing commit stream; never glob data."""
    from woof import remote_worker as rw
    fields = {"schema", "action", "workspace", "job", "domain", "after_sequence" if metadata_only else "sequence"}
    if not (sequence is not None and request.get("action") == "stream-artifact") and set(request) - fields:
        raise ValueError("unsupported remote artifact request fields")
    if sequence is None and "sequence" in request:
        sequence = _sequence(request["sequence"])
    elif sequence is not None:
        sequence = _sequence(sequence)
    after_sequence = _sequence(request.get("after_sequence", 0), cursor=True) if metadata_only else 0
    domain = _domain(request.get("domain", 1))
    directory = rw._directory(workspace, request.get("job"))
    record, state = rw._record(directory), rw._status(directory)
    result = {"schema": SCHEMA, "job_id": record["id"], "remote_output_root": record["outdir"],
              "run_root": str(run_root(record)),
              "available_domains": [], "frames": [], "waiting": True}
    if metadata_only:
        result.update(schema=INDEX_SCHEMA, domain=domain, entries=[], next_after_sequence=None, latest_sequence=None)
        result.pop("frames")
    bound = bound_manifest(record, state)
    if bound is None:
        return result
    root, manifest_path, manifest, manifest_bytes, started, producer_binding = bound
    pid = manifest["pid"]
    result.update({"run_id": manifest["run_id"], "remote_pid": pid,
                   "run_manifest": {"remote_path": str(manifest_path), "sha256": _sha(manifest_bytes),
                                    "utf8": manifest_bytes.decode("utf-8")}})
    if producer_binding is not None:
        result["producer_binding"] = producer_binding
    events_path = _inside(manifest.get("events_path"), root)
    if events_path.stat().st_size > MAX_EVENTS:
        raise ValueError("This run's event stream exceeds the 64 MiB preview scan limit")
    selected, selected_bytes, last_sequence, domains, scanned = None, None, 0, set(), 0
    indexed, more_entries, latest_sequence = [], False, None
    with events_path.open("rb") as stream:
        for index in range(MAX_RECORDS + 1):
            line = stream.readline(MAX_LINE + 1)
            if not line:
                break
            scanned += len(line)
            if len(line) > MAX_LINE or scanned > MAX_EVENTS or index == MAX_RECORDS:
                raise ValueError("This run's commit stream exceeds the bounded preview record limit")
            if not line.endswith(b"\n"):
                if state["state"] in rw.TERMINAL:
                    raise ValueError("Terminal remote job has an incomplete final event line")
                break
            event = json.loads(line)
            if (not isinstance(event, dict) or event.get("schema_version") != "gpuwm.run-plan.event.v1"
                    or type(event.get("sequence")) is not int or event["sequence"] <= last_sequence):
                raise ValueError("Remote run event schema or increasing sequence is invalid")
            last_sequence = event["sequence"]
            if event.get("event") != "output_committed":
                continue
            emitted = event.get("emitted_unix_ms")
            if type(emitted) is not int:
                raise ValueError("Committed output has no exact publication timestamp")
            if emitted < started:
                continue
            event_domain = _domain(event.get("domain"))
            domains.add(event_domain)
            if event_domain == domain and metadata_only:
                _timestamp(event.get("valid_time"))
                latest_sequence = event["sequence"]
                if event["sequence"] > after_sequence:
                    if len(indexed) < MAX_INDEX_PAGE:
                        indexed.append({"sequence": event["sequence"], "domain": domain, "valid_time": event["valid_time"]})
                    else:
                        more_entries = True
            if event_domain == domain and (sequence is None or event["sequence"] == sequence):
                selected, selected_bytes = event, line
    result["available_domains"] = sorted(domains)
    if metadata_only:
        result.update(entries=indexed, latest_sequence=latest_sequence, waiting=latest_sequence is None,
                      next_after_sequence=indexed[-1]["sequence"] if more_entries else None)
        return _bounded(result)
    if selected is None:
        return _bounded(result)
    if len(selected_bytes) > 16 * 1024:
        raise ValueError("Selected frame commit exceeds the 16 KiB transport metadata limit")
    _timestamp(selected.get("valid_time"))
    path = _inside(selected.get("path"), root)
    before = _stamp(path)
    if before[2] <= 0:
        raise ValueError(f"Committed frame '{path.name}' is empty")
    if selected.get("size_bytes") is not None and selected["size_bytes"] != before[2]:
        raise ValueError("Committed remote WRF byte length changed after publication")
    digest = _file_sha(path)
    if _stamp(path) != before:
        raise ValueError("Committed remote WRF file changed while hashing; refresh its commit")
    frame = {"remote_path": str(path), "sha256": digest, "size_bytes": before[2],
             "domain": domain, "valid_time": selected["valid_time"],
             "commit": {"remote_path": str(events_path), "sequence": selected["sequence"],
                        "sha256": _sha(selected_bytes), "utf8": selected_bytes.decode("utf-8")}}
    frame["id"] = _sha(_encoded([record["id"], manifest["run_id"], frame]))
    result.update({"waiting": False, "frames": [frame]})
    return _bounded(result)


def _finite_seconds(value, *, positive=False):
    import math
    return (float(value) if type(value) in (int, float) and math.isfinite(value)
            and (value > 0 if positive else value >= 0) else None)


def _progress_schedule(record):
    """Only the immutable, hash-bound TOML supplies the planned save cadence."""
    import tomllib
    if not record.get("snapshot_config"):
        return None
    path = _inside(record["snapshot_config"], Path(record["snapshot_config"]).parent)
    with path.open("rb") as stream:
        raw = stream.read(128 * 1024 + 1)
    # The saved snapshot is the document the run loads, so its own recorded
    # digest binds it. The source file's digest describes a different file.
    if len(raw) > 128 * 1024 or _sha(raw) != record.get("snapshot_sha256"):
        raise ValueError("Progress schedule does not match the saved configuration")
    config = tomllib.loads(raw.decode("utf-8"))
    experiment = config.get("experiment", {})
    total = _finite_seconds(experiment.get("run_seconds"), positive=True)
    restart = _finite_seconds(experiment.get("restart_interval_s"))
    domains = config.get("domain")
    if total is None or restart is None or not isinstance(domains, list) or not 1 <= len(domains) <= 999:
        raise ValueError("Saved progress schedule has invalid timing or domains")
    schedule = []
    for domain in domains:
        grid_id = _domain(domain.get("grid_id"))
        interval = _finite_seconds(domain.get("history_interval_s"), positive=True)
        if interval is None or any(item[0] == grid_id for item in schedule):
            raise ValueError("Saved progress schedule has invalid output cadence or duplicate domains")
        schedule.append((grid_id, interval))
    start_time = experiment.get("start_time")
    if isinstance(start_time, datetime):
        start_time = start_time.isoformat()
    return {"start_ms": _timestamp(start_time), "run_seconds": total,
            "restart_interval_s": restart, "domains": schedule}


def _next_planned_save(model_seconds, interval, total):
    """The next configured boundary strictly after the reported model clock."""
    import math
    if model_seconds is None or not interval or model_seconds >= total:
        return None
    next_seconds = (math.floor(model_seconds / interval + 1e-9) + 1) * interval
    return next_seconds if next_seconds <= total + 1e-7 else None


def _forecast_progress(record, manifest, manifest_bytes, root, model, outputs, heartbeat, phase):
    schedule = _progress_schedule(record)
    if schedule is None:
        return None
    model = model or {}
    elapsed = _finite_seconds(model.get("model_seconds"))
    if elapsed is None:
        elapsed = _finite_seconds((heartbeat or {}).get("model_elapsed_seconds"))
    total = schedule["run_seconds"]
    if elapsed is not None and elapsed > total + 1e-6:
        raise ValueError("Native progress exceeds this saved forecast duration")
    def valid_time(seconds):
        if seconds is None:
            return None
        return datetime.fromtimestamp(schedule["start_ms"] / 1000 + seconds,
                                      timezone.utc).isoformat().replace("+00:00", "Z")
    def saved_seconds(event):
        seconds = (_timestamp(event["valid_time"]) - schedule["start_ms"]) / 1000
        return seconds if 0 <= seconds <= total else None
    clocks = {}
    for row in model.get("domains", []):
        seconds = _finite_seconds(row.get("model_seconds"))
        if seconds is not None and seconds <= total + 1e-6:
            clocks[_domain(row.get("domain"))] = seconds
    root_id = model.get("domain")
    if type(root_id) is int and elapsed is not None:
        clocks[root_id] = elapsed
    domains = []
    for grid_id, interval in schedule["domains"]:
        current = clocks.get(grid_id)
        # With one domain the heartbeat's clock is unambiguous; on a tree,
        # absent child clocks stay unavailable instead of borrowing d01's.
        if current is None and len(schedule["domains"]) == 1:
            current = elapsed
        next_seconds = _next_planned_save(current, interval, total)
        domains.append({"grid_id": grid_id, "model_seconds": current,
                        "history_interval_s": interval,
                        "last_save_model_seconds": saved_seconds(outputs[grid_id]) if grid_id in outputs else None,
                        "next_save_model_seconds": next_seconds,
                        "next_save_in_seconds": None if next_seconds is None else max(0., next_seconds - current)})
    checkpoint = {"interval_seconds": schedule["restart_interval_s"], "last_saved_model_seconds": None}
    # The supervisor validates a checkpoint before publishing this pointer.
    # Read only its owned path/name using the canonical discovery grammar.
    named = model.get("last_checkpoint") or (heartbeat or {}).get("last_checkpoint")
    if isinstance(named, str):
        from woof.resume import _CHECKPOINT_NAME, _INSTANT_FORMAT
        try:
            path = _inside(named, root)
            match = _CHECKPOINT_NAME.fullmatch(path.name)
            if match and int(match.group("grid_id")) == min(row[0] for row in schedule["domains"]):
                when = datetime.strptime(match.group("instant"), _INSTANT_FORMAT).replace(tzinfo=timezone.utc)
                seconds = (int(when.timestamp() * 1000) - schedule["start_ms"]) / 1000
                if elapsed is not None and 0 <= seconds <= elapsed:
                    checkpoint["last_saved_model_seconds"] = seconds
        except (OSError, ValueError):
            pass
    next_checkpoint = _next_planned_save(elapsed, checkpoint["interval_seconds"], total)
    checkpoint.update(next_model_seconds=next_checkpoint,
                      in_seconds=None if next_checkpoint is None else max(0., next_checkpoint - elapsed))
    outer_step = model.get("outer_step", (heartbeat or {}).get("outer_step"))
    if type(outer_step) is not int or outer_step < 0:
        outer_step = None
    updated = model.get("emitted_unix_ms")
    if updated is None and heartbeat:
        updated = _timestamp(heartbeat["updated_at_utc"])
    return {"schema": "arwen.forecast-progress.v1", "outer_step": outer_step,
            "model_seconds": elapsed, "run_seconds": total,
            "wall_seconds": _finite_seconds(model.get("wall_seconds")),
            "speed_x": _finite_seconds(model.get("speed_x"), positive=True),
            "step_ms": _finite_seconds(model.get("step_ms"), positive=True),
            "valid_time": valid_time(elapsed), "updated_unix_ms": updated, "phase": phase,
            "domains": domains, "checkpoint": checkpoint,
            "source": {"run_id": manifest["run_id"], "manifest_sha256": _sha(manifest_bytes),
                       "snapshot_config_sha256": record["snapshot_sha256"],
                       "event_sequence": model.get("sequence")}}


def _pipeline_progress(events, result, state, started):
    """Observed acquisition/preparation facts, separate from integration clocks."""
    stage = result.get("stage", "starting")
    if stage.startswith("preparing:"):
        stage = "prepare"
    phase = result.get("phase", stage)
    stage_started, updated, finished_wall = started, started, None
    acquisition, preparation, files = {}, None, {}
    for event in events:
        emitted = event["emitted_unix_ms"]
        updated = max(updated, emitted)
        tag = event.get("event")
        if tag == "stage_started":
            stage_started, finished_wall = emitted, None
        elif tag == "stage_finished":
            finished_wall = _finite_seconds(event.get("wall_seconds"))
        supplied = event.get("acquisition")
        if isinstance(supplied, dict) and supplied.get("schema") == "arwen.acquisition-progress.v1":
            for key in ("source", "provider", "phase", "dataset"):
                value = supplied.get(key)
                if isinstance(value, str) and len(value) <= 160:
                    acquisition[key] = value
            for key in ("requests_completed", "requests_total", "request_index", "files_completed", "files_total",
                        "forcing_hours", "forcing_times_total", "forcing_times_completed", "bytes_available", "transferred_bytes"):
                value = supplied.get(key)
                if type(value) is int and 0 <= value < 1 << 63:
                    acquisition[key] = value
            if type(supplied.get("reused")) is bool:
                acquisition["reused"] = supplied["reused"]
        name = event.get("file")
        if tag in ("fetch_started", "fetch_progress", "fetch_completed") and isinstance(name, str) and 0 < len(name) <= 512:
            item = files.setdefault(name, {})
            if tag == "fetch_started":
                item.clear()
            for key in ("bytes", "expected_bytes"):
                value = event.get(key)
                if type(value) is int and 0 <= value < 1 << 63:
                    item[key] = value
            if tag == "fetch_completed":
                item["completed"] = event.get("failed") is False
        if event.get("code") == "preparation_progress" and isinstance(event.get("preparation"), dict):
            supplied = event["preparation"]
            if supplied.get("schema") in ("gpuwm.prep-stage.v1", "gpuwm.prepare-progress/v1"):
                preparation = {key: supplied[key] for key in
                    ("schema", "label", "stage", "event", "backend", "index", "count", "phase", "phase_index", "phases_total", "elapsed_seconds", "outcome")
                    if key in supplied and isinstance(supplied[key], (str, int, float))
                    and len(str(supplied[key])) <= 512}
    if files:
        acquisition.setdefault("transferred_bytes", sum(item.get("bytes", 0) for item in files.values()))
        acquisition.setdefault("files_completed", sum(item.get("completed", False) for item in files.values()))
        expected = [item.get("expected_bytes") for item in files.values()]
        acquisition["expected_bytes"] = (sum(expected) if all(type(n) is int for n in expected)
                                           and len(files) == acquisition.get("files_total") else None)
    if stage == "fetch" and acquisition.get("phase"):
        phase = acquisition["phase"]
    elif stage in ("prepare", "initialize") and preparation is not None:
        phase = preparation.get("label", preparation.get("phase", phase))
    now = int(time.time() * 1000)
    if state.get("ended_at"):
        now = min(now, _timestamp(state["ended_at"]))
    value = {"schema": "arwen.pipeline-progress.v1", "stage": stage, "phase": phase,
             "state": state.get("state"), "started_unix_ms": stage_started, "updated_unix_ms": updated,
             "wall_seconds": (finished_wall if finished_wall is not None else max(0., (now - stage_started) / 1000.))}
    if acquisition:
        value["acquisition"] = acquisition
    if preparation is not None:
        value["preparation"] = preparation
    return value


def native_progress(record, state):
    """Small native progress/failure summary; never reads a meteorological file."""
    import math
    bound = bound_manifest(record, state)
    if bound is None:
        return {}
    root, _manifest_path, manifest, manifest_bytes, started, _producer_binding = bound
    result = {}
    heartbeat, latest_model, outputs, observed_events = None, None, {}, []
    progress_path = manifest.get("progress_path")
    if progress_path and Path(progress_path).exists():
        progress, _ = _raw(_inside(progress_path, root), 64 * 1024)
        from woof.supervisor import HEARTBEAT_SCHEMA
        if (progress.get("schema") == HEARTBEAT_SCHEMA and progress.get("run_id") == manifest["run_id"]
                and progress.get("pid") == manifest["pid"] and progress.get("config_digest") == record.get("snapshot_sha256")
                and _timestamp(progress.get("started_at_utc")) == started
                and _timestamp(progress.get("updated_at_utc")) >= started):
            heartbeat = progress
            elapsed = progress.get("model_elapsed_seconds")
            if type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0:
                result["model_elapsed_seconds"] = elapsed
            phase = progress.get("status")
            if isinstance(phase, str) and len(phase) <= 160:
                result["stage"] = phase
                result["phase"] = phase
                result["phase_updated_unix_ms"] = _timestamp(progress["updated_at_utc"])
    events_path = _inside(manifest.get("events_path"), root)
    with events_path.open("rb") as stream:
        size = stream.seek(0, 2)
        start = max(0, size - 512 * 1024)
        stream.seek(start)
        if start:
            stream.readline(MAX_LINE + 1)  # Discard only the truncated leading record.
        lines = stream.read(512 * 1024).splitlines(keepends=True)
    last_sequence = 0
    for line in lines:
        if not line.endswith(b"\n"):
            break
        if len(line) > MAX_LINE:
            raise ValueError("Native status event exceeds its bounded record length")
        event = json.loads(line)
        if (not isinstance(event, dict) or event.get("schema_version") != "gpuwm.run-plan.event.v1"
                or type(event.get("sequence")) is not int or event["sequence"] <= last_sequence):
            raise ValueError("Native status event identity or sequence is invalid")
        last_sequence = event["sequence"]
        emitted = event.get("emitted_unix_ms")
        if type(emitted) is not int or emitted < started:
            continue
        observed_events.append(event)
        tag = event.get("event")
        phase = event.get("phase")
        if (isinstance(phase, str) and phase and len(phase) <= 160
                and emitted >= result.get("phase_updated_unix_ms", started)):
            result["phase"] = phase
            result["phase_updated_unix_ms"] = emitted
        if tag in ("stage_started", "stage_finished", "failed") and isinstance(event.get("stage"), str):
            result["stage"] = event["stage"][:160]
        if tag == "output_committed" and isinstance(event.get("valid_time"), str):
            _timestamp(event["valid_time"])
            result["valid_time"] = event["valid_time"]
            if type(event.get("domain")) is int and 1 <= event["domain"] <= 999:
                outputs[event["domain"]] = event
        if tag == "model_progress":
            elapsed = event.get("model_seconds")
            if type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0:
                if latest_model is not None and elapsed < latest_model["model_seconds"]:
                    raise ValueError("Native status model clock moved backward")
                latest_model = event
                result["model_elapsed_seconds"] = max(elapsed, result.get("model_elapsed_seconds", 0))
        if tag == "failed" and isinstance(event.get("message"), str):
            message = " ".join(event["message"].split())
            if message:
                result["error"] = message[:1600]
        if (tag == "warning" and event.get("code") == RENDER_BASEMAP_MISSING
                and isinstance(event.get("message"), str)):
            # The renderer drew without its map files.  Same field the
            # terminal workspace's local reader fills, so a job on another
            # machine shows it the way a local one does.
            warning = " ".join(event["message"].split())
            if warning:
                result["render_warning"] = warning[:1600]
        render_summary = event.get("render_summary")
        if render_summary is None and isinstance(event.get("summary"), dict):
            render_summary = event["summary"].get("render_summary")
        if isinstance(render_summary, dict) and render_summary.get("schema") == "gpuwm.render-summary.v1":
            try:
                summary_size = len(_encoded(render_summary))
            except (ValueError, TypeError):
                summary_size = 64 * 1024 + 1
            if summary_size <= 64 * 1024:
                result["render_summary"] = render_summary
        if tag == "completed":
            result["stage"] = "completed"
    render_summary = result.get("render_summary")
    if isinstance(render_summary, dict) and isinstance(render_summary.get("summary_path"), str):
        try:
            from woof.render_receipts import merge_recorded_summary
            summary_path = _inside(render_summary["summary_path"], root)
            merged = merge_recorded_summary(summary_path.parent, render_summary)
            if len(_encoded(merged)) <= 60 * 1024:
                result["render_summary"] = merged
        except (OSError, ValueError, KeyError, TypeError):
            # The native result remains valid if an optional legacy receipt is
            # absent or stale. Never discard current clocks for that reason.
            pass
    progress = _forecast_progress(record, manifest, manifest_bytes, root, latest_model,
                                  outputs, heartbeat, result.get("phase", result.get("stage")))
    if progress is not None:
        result["progress"] = progress
        result["pipeline_progress"] = _pipeline_progress(observed_events, result, state, started)
    return result


def stream(request, workspace, output):
    """Fixed binary operation; selectors name a known committed event, not a path."""
    fields = {"schema", "action", "workspace", "job", "domain", "sequence", "expected_frame_sha256",
              "expected_commit_sha256", "expected_manifest_sha256"}
    if (not isinstance(request, dict) or set(request) != fields
            or request.get("schema") != "gpuwm.remote.request.v1" or request.get("action") != "stream-artifact"
            or type(request.get("sequence")) is not int or request["sequence"] <= 0
            or any(not isinstance(request.get(key), str) or not HEX.fullmatch(request[key])
                   for key in ("expected_frame_sha256", "expected_commit_sha256", "expected_manifest_sha256"))):
        raise ValueError("Invalid committed artifact stream binding")
    value = catalog(request, workspace, sequence=request["sequence"])
    if value["waiting"] or len(value["frames"]) != 1:
        raise ValueError("The selected committed frame is no longer available")
    frame = value["frames"][0]
    if (frame["sha256"] != request["expected_frame_sha256"]
            or frame["commit"]["sha256"] != request["expected_commit_sha256"]
            or value["run_manifest"]["sha256"] != request["expected_manifest_sha256"]):
        raise ValueError("Committed artifact authority changed since discovery; refresh the frame")
    path, digest, copied = Path(frame["remote_path"]), hashlib.sha256(), 0
    before = _stamp(path)
    with path.open("rb") as source:
        while block := source.read(min(1024 * 1024, frame["size_bytes"] + 1 - copied)):
            copied += len(block)
            if copied > frame["size_bytes"]:
                raise ValueError("Committed frame grew during transfer")
            digest.update(block)
            output.write(block)
    output.flush()
    if copied != frame["size_bytes"] or digest.hexdigest() != frame["sha256"] or _stamp(path) != before:
        raise ValueError("Committed frame changed during transfer; incomplete local bytes must be discarded")


def stream_main():
    from woof import remote_worker as rw
    try:
        # One ownership provider answers the platform question at every door:
        # this stream serves a job whose ownership is established the same way.
        rw._ownership_provider()
        payload = sys.stdin.buffer.read(rw.MAX_BYTES + 1)
        if len(payload) > rw.MAX_BYTES:
            raise ValueError("artifact stream request exceeds 128 KiB")
        request = json.loads(payload)
        if not isinstance(request, dict):
            raise ValueError("artifact stream request must be a JSON object")
        if request.get("action") == "stream-native-plot":
            from woof.remote_native_plots import stream as native_plot_stream
            native_plot_stream(request, rw._workspace(request), sys.stdout.buffer)
        else:
            stream(request, rw._workspace(request), sys.stdout.buffer)
        return 0
    except (OSError, ValueError, KeyError) as error:
        print("remote artifact: " + str(error)[:4000], file=sys.stderr)
        return 2


def _require_disk(folder, size, name):
    """Refuse a transfer the receiving disk cannot hold, before a byte is sent.

    It would stop part way with the disk full.  A file's size is no other reason to refuse it: a 3 km grid of
    368 x 368 cells already writes 512 MiB an hour.
    """
    import shutil
    free = shutil.disk_usage(folder).free
    if free < size + DISK_MARGIN:
        raise ValueError(f"{name} is {size / 2**30:.2f} GiB and the disk that holds {folder} has "
                         f"{free / 2**30:.2f} GiB free. Free some space there, or name a folder on another disk "
                         "with --cache-root")


def _download(command, request, path, frame, *, timeout=180):
    """One SSH stream to a private temporary file; commit after SHA/exit.

    ``timeout`` is how long the stream may stand still, not how long it may take: a large file on a slow line
    arrives for as long as its bytes do.
    """
    _require_disk(path.parent, frame["size_bytes"], PurePosixPath(str(frame.get("remote_path") or path.name)).name)
    temporary = path.with_name("." + path.name + "." + secrets.token_hex(8) + ".part")
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    errors, failure, finished = bytearray(), [], threading.Event()
    arrived = [time.monotonic()]

    def copy():
        try:
            digest, copied = hashlib.sha256(), 0
            with temporary.open("xb") as destination:
                # read1: what has arrived, so a slow line counts as moving before a whole block is in
                while block := process.stdout.read1(1024 * 1024):
                    copied += len(block)
                    if copied > frame["size_bytes"]:
                        raise ValueError("SSH artifact stream exceeds its committed byte length")
                    digest.update(block)
                    destination.write(block)
                    arrived[0] = time.monotonic()
                destination.flush()
                os.fsync(destination.fileno())
            if copied != frame["size_bytes"] or digest.hexdigest() != frame["sha256"]:
                raise ValueError("SSH artifact bytes do not match the committed frame SHA-256 and size")
        except Exception as error:
            failure.append(error)
        finally:
            process.stdout.close()
            finished.set()

    def diagnostics():
        while block := process.stderr.read(4096):
            errors.extend(block[:max(0, 16384 - len(errors))])
        process.stderr.close()

    readers = [threading.Thread(target=copy, daemon=True), threading.Thread(target=diagnostics, daemon=True)]
    for reader in readers:
        reader.start()
    try:
        try:
            process.stdin.write(_encoded(request) + b"\n")
            process.stdin.flush()
        except (OSError, ValueError):
            pass  # a remote that exits before reading its request: its stream, exit and diagnostics decide
        finally:
            try:
                process.stdin.close()
            except (OSError, ValueError):
                pass  # the same early exit, met again when the buffered request flushes on close
        while process.poll() is None or not finished.is_set():
            if failure:
                raise ValueError(str(failure[0]))
            if time.monotonic() >= arrived[0] + timeout:
                raise ValueError("Committed frame transfer timed out; refresh to retry")
            time.sleep(.02)
        for reader in readers:
            reader.join(timeout=2)
        if failure:
            raise ValueError(str(failure[0]))
        if process.returncode != 0 or any(reader.is_alive() for reader in readers):
            raise ValueError("SSH artifact transfer failed: " + errors.decode("utf-8", errors="replace")[:2000])
        if path.exists():
            if path.is_symlink() or path.stat().st_size != frame["size_bytes"] or _file_sha(path) != frame["sha256"]:
                raise ValueError("Existing local artifact object has different bytes")
        else:
            os.replace(temporary, path)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        for reader in readers:
            reader.join(timeout=2)
        temporary.unlink(missing_ok=True)


def sync(args, command, stream_command):
    from woof.remote_cli import _transport
    domain = _domain(args.domain)
    request = {"schema": "gpuwm.remote.request.v1", "action": "artifacts", "workspace": args.workspace,
               "job": args.job, "domain": domain}
    if getattr(args, "sequence", None) is not None:
        request["sequence"] = _sequence(args.sequence)
    reply = _transport(command, request, timeout=120)
    if not reply["ok"]:
        raise ValueError(reply["error"]["message"])
    value = reply.get("artifacts")
    if not isinstance(value, dict) or value.get("schema") != SCHEMA or value.get("job_id") != args.job:
        raise ValueError("Node returned artifact metadata for a different job")
    if value.get("waiting") is True:
        return {"artifacts": value, "transferred_bytes": 0}
    frames = value.get("frames")
    if not isinstance(frames, list) or len(frames) != 1:
        raise ValueError("Node artifact response must name one selected-domain frame")
    frame = frames[0]
    if (frame.get("domain") != domain or type(frame.get("size_bytes")) is not int
            or frame["size_bytes"] <= 0 or not HEX.fullmatch(str(frame.get("sha256", "")))):
        raise ValueError("Node artifact size, domain or SHA binding is invalid")
    from woof.remote_artifact_cache import Cache, CacheRecovery
    stream_request = {**request, "action": "stream-artifact", "sequence": frame["commit"]["sequence"],
                      "expected_frame_sha256": frame["sha256"], "expected_commit_sha256": frame["commit"]["sha256"],
                      "expected_manifest_sha256": value["run_manifest"]["sha256"]}
    try:
        size = frame["size_bytes"]
        with Cache(args.cache_root, target_bytes=max(MAX_CACHE, 4 * size), max_frame_bytes=max(MAX_CACHE // 4, size),
                   reader_leases=getattr(args, "reader_leases", False)) as cache:
            path, transferred, cache_status = cache.obtain(frame, lambda path: _download(stream_command, stream_request, path, frame))
    except CacheRecovery as recovery:
        value.update(waiting=True, frames=[])
        return {"artifacts": value, "transferred_bytes": 0,
                "cache_recovery": {"schema": "arwen.artifact-cache-recovery.v1", "sha256": recovery.digest,
                                   "reason": "corrupt_retained_object"}}
    frame["path"] = str(path)
    return {"artifacts": value, "transferred_bytes": transferred, "cache": cache_status}


#: How many committed files one retrieval walks. A run's whole output set is
#: bounded by its own commit stream, and this is the bound the client states
#: rather than discovering it after thousands of transfers.
MAX_OUTPUT_SET = 20_000


def sync_outputs(args, command, stream_command):
    """Retrieve this run's committed output set, verified file by file.

    The set is the run manifest's own commit stream, walked page by page
    through the timeline door, and each file is fetched through the same
    verified transfer one frame uses: the node states the digest it committed
    and the transfer refuses on any other bytes. A file already in the cache
    with that digest is not fetched again, so an interrupted retrieval resumes
    rather than starting over, and the receipt names every file with its digest.
    """
    from woof.remote_artifact_cache import _owned_directory
    from woof.remote_cli import _transport
    domain = _domain(args.domain)
    base = {"schema": "gpuwm.remote.request.v1", "workspace": args.workspace, "job": args.job,
            "domain": domain}
    root = _owned_directory(Path(args.cache_root))
    entries, cursor, waiting = [], _sequence(getattr(args, "after_sequence", 0) or 0, cursor=True), True
    while True:
        page = _transport(command, {**base, "action": "artifact-index", "after_sequence": cursor}, timeout=120)
        if not page["ok"]:
            raise ValueError(page["error"]["message"])
        value = page.get("artifact_index")
        if (not isinstance(value, dict) or value.get("schema") != INDEX_SCHEMA
                or value.get("job_id") != args.job or value.get("domain") != domain
                or not isinstance(value.get("entries"), list)):
            raise ValueError("Node returned an invalid committed output page for this job and domain")
        waiting = bool(value.get("waiting", True))
        entries += value["entries"]
        if len(entries) > MAX_OUTPUT_SET:
            raise ValueError(f"This run has committed more than {MAX_OUTPUT_SET} files in this domain "
                             "and one retrieval carries at most that many. Retrieve a narrower window "
                             "with --after-sequence, or retrieve selected frames instead.")
        cursor = value.get("next_after_sequence")
        if cursor is None:
            break
    files, transferred = [], 0
    for entry in entries:
        reply = _transport(command, {**base, "action": "artifacts", "sequence": _sequence(entry["sequence"])},
                           timeout=120)
        if not reply["ok"]:
            raise ValueError(reply["error"]["message"])
        value = reply.get("artifacts")
        frames = value.get("frames") if isinstance(value, dict) else None
        if (not isinstance(value, dict) or value.get("schema") != SCHEMA or value.get("job_id") != args.job
                or not isinstance(frames, list) or len(frames) != 1):
            raise ValueError("Node committed output response must name one selected-domain frame")
        frame = frames[0]
        if (frame.get("domain") != domain or type(frame.get("size_bytes")) is not int
                or frame["size_bytes"] <= 0
                or not HEX.fullmatch(str(frame.get("sha256", "")))):
            raise ValueError("Node committed output size, domain or SHA binding is invalid")
        name = PurePosixPath(str(frame.get("remote_path", ""))).name
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            raise ValueError("Node committed output does not name one retrievable file")
        directory = _owned_directory(root / f"d{domain:02d}")
        path = directory / name
        if path.exists() and not path.is_symlink() and path.stat().st_size == frame["size_bytes"] and _file_sha(path) == frame["sha256"]:
            state = "retained"
        else:
            _download(stream_command, {**base, "action": "stream-artifact",
                                       "sequence": frame["commit"]["sequence"],
                                       "expected_frame_sha256": frame["sha256"],
                                       "expected_commit_sha256": frame["commit"]["sha256"],
                                       "expected_manifest_sha256": value["run_manifest"]["sha256"]},
                      path, frame, timeout=600)
            if path.stat().st_size != frame["size_bytes"] or _file_sha(path) != frame["sha256"]:
                raise ValueError("A retrieved committed output failed its byte identity check")
            transferred += frame["size_bytes"]
            state = "transferred"
        files.append({"sequence": frame["commit"]["sequence"], "domain": domain,
                      "valid_time": entry.get("valid_time"), "path": str(path),
                      "remote_path": frame.get("remote_path"), "bytes": frame["size_bytes"],
                      "sha256": frame["sha256"], "state": state})
    receipt = {"schema": OUTPUT_SET_SCHEMA, "job_id": args.job, "domain": domain,
               "run_complete": not waiting and bool(files), "files": files,
               "bytes": sum(row["bytes"] for row in files), "transferred_bytes": transferred}
    document = root / f"committed-outputs-d{domain:02d}.json"
    document.write_bytes(_encoded(receipt))
    receipt["receipt_path"] = str(document)
    return {"committed_outputs": receipt, "transferred_bytes": transferred}


def index(args, command):
    """Metadata-only timeline page from the same native commit authority."""
    from woof.remote_cli import _transport
    domain = _domain(args.domain)
    request = {"schema": "gpuwm.remote.request.v1", "action": "artifact-index", "workspace": args.workspace,
               "job": args.job, "domain": domain, "after_sequence": _sequence(args.after_sequence, cursor=True)}
    reply = _transport(command, request, timeout=120)
    if not reply["ok"]:
        raise ValueError(reply["error"]["message"])
    value = reply.get("artifact_index")
    if (not isinstance(value, dict) or value.get("schema") != INDEX_SCHEMA or value.get("job_id") != args.job
            or value.get("domain") != domain or not isinstance(value.get("entries"), list)
            or len(value["entries"]) > MAX_INDEX_PAGE):
        raise ValueError("Node returned an invalid artifact timeline page for this job and domain")
    previous = args.after_sequence
    for entry in value["entries"]:
        if not isinstance(entry, dict) or set(entry) != {"sequence", "domain", "valid_time"}:
            raise ValueError("Node timeline entry contains unsupported metadata")
        sequence = _sequence(entry["sequence"])
        if entry["domain"] != domain or sequence <= previous:
            raise ValueError("Node timeline entries do not have increasing selected-domain sequences")
        _timestamp(entry["valid_time"])
        previous = sequence
    cursor = value.get("next_after_sequence")
    if cursor is not None and (not value["entries"] or _sequence(cursor) != previous):
        raise ValueError("Node timeline page cursor does not match its last committed entry")
    latest = value.get("latest_sequence")
    if type(value.get("waiting")) is not bool:
        raise ValueError("Node timeline is missing its exact readiness state")
    if latest is None:
        if value["waiting"] is not True or value["entries"]:
            raise ValueError("Node timeline readiness disagrees with its committed entries")
    else:
        _sequence(latest)
        if (value["waiting"] is not False or (value["entries"] and latest < previous)
                or (cursor is not None and latest <= cursor)
                or (cursor is None and value["entries"] and latest != previous)
                or (not value["entries"] and latest > args.after_sequence)):
            raise ValueError("Node timeline pagination does not account for its latest committed time")
    return {"artifact_index": _bounded(value)}


# --- Names of 3.0.19, kept for programs that import them ---
MAX_FRAME = 512 * 1024 * 1024
