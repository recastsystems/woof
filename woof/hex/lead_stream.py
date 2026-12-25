"""Lead stream: a packaged regional source's later leads are composed while the region's forecast steps.

THE BREAKAGE THIS PREVENTS (the WOOF gate row hex-region-refs-m001, a REFS member on a 3 km region, woof hex 0.7.8 on
gpuwm 3.0.16, 16 Dec 2026): the regional door's intermediate stage composed every hourly lead of the member
(``woof source-intermediate``, about 12.5 s a lead on a home node, one lead after another) before the init could
start, although the init reads only the start's lead and the forecast's first step only the first two boundary times.
On a customer box that stage took 141 s of the 204 s from the door's start to the first step, and the first map came
356 s after the order against a 300 s bar.

WHAT RUNS NOW. The intermediate stage starts the same ``intermediate`` command (the same engine call, the same
arguments) beside the later stages, so every lead is the file the old order wrote. The engine writes each lead and
then its export receipt; :class:`LeadPublisher` checks each receipt (valid time, bytes, sha256, the mesh support the
export authenticated) and publishes the lead under a ready marker (``lbc_producer.INTERMEDIATE_READY``), in time
order. The stage returns once the start's lead is published: the init reads it while the next lead is composed,
``lbc --stream`` writes each boundary hour once its lead is published (the first two before the forecast starts), and
the forecast admits each hour by its own ready marker.

``--boundary-stream off`` (or ``WOOF_HEX_BOUNDARY_STREAM=off``) keeps the old order.
"""
from __future__ import annotations

from .met_names import met_name
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any, Sequence

from .errors import MpasPortError

FORMAT = "%Y-%m-%d_%H:%M:%S"
#: The start's lead and its level counts, read by the init and the boundaries before the last lead exists (the name
#: the regional door's streamed table road uses, regional_door._FIRST_TIMES, so its readers need no second branch).
FIRST_TIMES = "intermediate-first.json"
FIRST_SCHEMA = "gpuwm-hex.packaged-intermediates-first/v1"
#: How long one lead may take after the one before it (the download beside the mesh may still be running when the
#: compose starts, and a home node took 161 s to download a REFS member's seven leads).
LEAD_WAIT_SECONDS = 1800.0


class LeadStreamRefusal(MpasPortError):
    """A lead the stream could not publish, in the words of the stage that failed."""


def valid_times(cycle: str, first_lead: int, last_lead: int) -> list[str]:
    """The valid times a packaged series writes: every hour of the cycle from the first lead through the last."""
    start = datetime.strptime(cycle, "%Y-%m-%dT%H")
    return [(start + timedelta(hours=lead)).strftime(FORMAT) for lead in range(int(first_lead), int(last_lead) + 1)]


def met_path(met_dir: Path, valid_time: str) -> Path:
    """The engine's file name for a lead: ``MET:YYYY-MM-DD_HH``."""
    return Path(met_dir) / met_name("MET", valid_time[:13])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_lead(met_dir: Path, valid_time: str, *, support: Path | None = None) -> dict[str, Any] | None:
    """The lead's file once the engine's export receipt for it checks; None while it is not written.

    The engine writes the file, then its receipt (``MET:...receipt.json``: the output's path, bytes and sha256, the
    valid time, the level counts, the mesh support it authenticated). A receipt naming another time, other bytes or
    another mesh support is refused: the packaged road's end-of-stage checks
    (packaged_intermediate.build_packaged_intermediates), made on each lead as it lands."""
    path = met_path(met_dir, valid_time)
    receipt = path.with_name(path.name + ".receipt.json")
    if not receipt.is_file():
        return None
    try:
        document = json.loads(receipt.read_text(encoding="utf-8"))
    except ValueError:
        return None  # the receipt is still being written
    output = document.get("output") or {}
    if str(document.get("valid_time", ""))[:19] != valid_time.replace("_", "T"):
        raise LeadStreamRefusal(f"{receipt} is the export of {document.get('valid_time')}, not of {valid_time}")
    if Path(str(output.get("path"))).name != path.name or not path.is_file():
        raise LeadStreamRefusal(f"{receipt} names {output.get('path')}, not {path}")
    size = path.stat().st_size
    digest = _sha256(path)
    if size != output.get("bytes") or digest != output.get("sha256"):
        raise LeadStreamRefusal(f"{path} is not the file its export receipt names (bytes or sha256 differ)")
    if support is not None and Path(support).is_file():
        sealed = json.loads(Path(support).read_text(encoding="utf-8"))
        held = document.get("target_support") or {}
        mesh = sealed.get("mesh") or {}
        if (held.get("contract_sha256") != _sha256(Path(support)) or held.get("mesh_sha256") != mesh.get("sha256")
                or _sha256(Path(mesh["path"])) != mesh.get("sha256")):
            raise LeadStreamRefusal("The source export did not authenticate this mesh's support")
    return {"path": str(path), "valid_time": valid_time, "bytes": size, "sha256": digest,
            "export_receipt": str(receipt), "nfglevels": int(document["nfglevels"]),
            "nfgsoillevels": int(document["nfgsoillevels"])}


def compose_words(stage) -> str:
    """Why the compose ended without a lead: its own last sentence (``woof hex: ...``, the words the old order
    refused with, which a caller classes by), else its exit and its log."""
    row = stage.finish()
    try:
        lines = Path(row["log"]).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    said = next((line.removeprefix("woof hex:").strip() for line in reversed(lines)
                 if line.startswith("woof hex:")), "")
    return said or f"the source compose exited {row['returncode']}; see {row['log']}"


class LeadPublisher:
    """Publishes each lead of a background compose (``stage``: a card_fit.BackgroundStage) as the engine writes it,
    in time order.

    Each lead gets its ready marker ``MET:...ready.json`` (lbc_producer.INTERMEDIATE_READY: the valid time, path,
    bytes and sha256), which ``lbc --stream`` waits for; after the first ``first`` (the start's lead),
    :data:`FIRST_TIMES` carries them and the level counts the init and the boundaries read. A lead the compose never writes, or one that does not
    check, leaves lbc_producer.ENDPOINTS_FAILED with the reason, which ends every waiter at once, by name."""

    def __init__(self, stage, met_dir: Path, times: Sequence[str], *, support: Path | None, source: str,
                 cycle: str, first: int = 1, wait_seconds: float = LEAD_WAIT_SECONDS, poll_seconds: float = 0.1):
        self.stage, self.met_dir, self.times = stage, Path(met_dir), list(times)
        self.first = max(1, min(int(first), len(self.times)))
        self.support, self.source, self.cycle = support, source, cycle
        self.wait_seconds, self.poll_seconds = float(wait_seconds), float(poll_seconds)
        self.published: list[dict[str, Any]] = []
        self.error: BaseException | None = None
        self._first = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="lead-publisher", daemon=True)

    def start(self) -> "LeadPublisher":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float | None = None) -> bool:
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _wait(self, valid_time: str) -> dict[str, Any] | None:
        started = time.monotonic()
        while True:
            lead = checked_lead(self.met_dir, valid_time, support=self.support)
            if lead is not None:
                return lead
            if self._stop.is_set():
                return None
            if getattr(self.stage, "_ended", None) is not None:
                lead = checked_lead(self.met_dir, valid_time, support=self.support)
                if lead is not None:
                    return lead
                raise LeadStreamRefusal(compose_words(self.stage))
            if time.monotonic() - started > self.wait_seconds:
                raise LeadStreamRefusal(f"lead {valid_time} was not written in {self.wait_seconds:.0f} s; "
                                        f"see {getattr(self.stage, 'log', 'the compose log')}")
            time.sleep(self.poll_seconds)

    def _run(self) -> None:
        from .lbc_producer import ENDPOINTS_FAILED, INTERMEDIATE_READY, atomic_json_replace
        try:
            for valid_time in self.times:
                lead = self._wait(valid_time)
                if lead is None:
                    return
                if self.published and (lead["nfglevels"], lead["nfgsoillevels"]) != (
                        self.published[0]["nfglevels"], self.published[0]["nfgsoillevels"]):
                    raise LeadStreamRefusal(
                        f"{self.source}'s hours disagree on their first-guess levels: {valid_time} has "
                        f"{lead['nfglevels']} and {lead['nfgsoillevels']}, the start "
                        f"{self.published[0]['nfglevels']} and {self.published[0]['nfgsoillevels']}")
                path = Path(lead["path"])
                atomic_json_replace(path.with_name(path.name + ".ready.json"), {
                    "schema": INTERMEDIATE_READY, "valid_time": valid_time, "path": str(path),
                    "bytes": lead["bytes"], "sha256": lead["sha256"]})
                self.published.append(lead)
                if len(self.published) == self.first:
                    first = self.published[:self.first]
                    atomic_json_replace(self.met_dir / FIRST_TIMES, {
                        "schema": FIRST_SCHEMA, "source": self.source, "cycle": self.cycle,
                        "files": [{key: item[key] for key in ("path", "valid_time", "bytes", "sha256",
                                                              "export_receipt")} for item in first],
                        "levels": {"count": first[0]["nfglevels"], "init_switches": {
                            "--nfglevels": first[0]["nfglevels"], "--nfgsoillevels": first[0]["nfgsoillevels"]}}})
                    self._first.set()
        except BaseException as error:  # noqa: BLE001 - said in ENDPOINTS_FAILED, which every waiter reads
            self.error = error
            failed = self.met_dir / ENDPOINTS_FAILED
            if not failed.exists():
                missing = next((t for t in self.times if t not in {p["valid_time"] for p in self.published}), None)
                try:
                    atomic_json_replace(failed, {"valid_time": missing, "error": f"{type(error).__name__}: {error}",
                                                 "message": str(error)})
                except OSError:
                    pass
        finally:
            self._first.set()

    def wait_first(self) -> list[dict[str, Any]]:
        """The first ``first`` leads once published; the refusal in the compose's own words when they were not."""
        self._first.wait()
        if len(self.published) < self.first:
            if isinstance(self.error, MpasPortError):
                raise self.error
            raise LeadStreamRefusal(str(self.error) if self.error is not None else "the lead stream was stopped")
        return self.published[:self.first]

    def record(self) -> dict[str, Any]:
        return {"leads": len(self.times), "published": len(self.published),
                **({"error": f"{type(self.error).__name__}: {self.error}"} if self.error is not None else {})}


__all__ = ["FIRST_TIMES", "LeadPublisher", "LeadStreamRefusal", "checked_lead", "compose_words", "met_path",
           "valid_times"]
