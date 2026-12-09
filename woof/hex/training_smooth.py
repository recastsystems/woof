"""Run a forecast against the cloud decisions from one specified training trajectory."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .errors import MpasPortError


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--training-smooth", choices=("capture", "replay"),
                        help="(experimental, training) capture the base forecast's cloud decisions, or use them for a training "
                             "perturbation; unset: the forecast is unchanged")
    parser.add_argument("--training-cloud-onset", choices=("live", "hold-radius", "hold-radius-and-extinction"), default="live",
                        help="(experimental, training) hold the base radius at liquid-cloud onset, optionally also at "
                             "extinction over boundary-layer cloud")
    parser.add_argument("--training-snow-donor", choices=("live", "hold-trace"), default="live",
                        help="(experimental, training) hold the base TEMPO donor decision for trace snow during training replay")
    parser.add_argument("--training-decisions", type=Path, metavar="DIR",
                        help="(experimental, training) decision tape written by capture, or read by replay")


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _context(args):
    """Identify the physical case independently of relocated inputs and perturbed flux tables."""
    files = {}
    for key in ("grid", "static", "init", "orographic_statistics", "invariant", "restart"):
        path = getattr(args, key, None)
        if path and Path(path).is_file():
            files[key] = _digest(path)
    lbc = getattr(args, "lbc_dir", None)
    if lbc:
        files["lbc"] = {p.name: _digest(p) for p in sorted(Path(lbc).glob("lbc.*.nc"))}
    fields = ("mesh", "start_time", "hours", "dt", "physics_suite", "physics_mode", "physics",
              "numerics", "dynamics", "time_integration_order", "acoustic_substeps", "monotonic")
    return {"schema": "hex.training-trajectory/v1", "files": files,
            "forecast": {key: getattr(args, key, None) for key in fields}}


def run(args, forecast):
    """Capture atomically. Reject a different case and finish reading the tape before reporting success."""
    mode = getattr(args, "training_smooth", None)
    directory = getattr(args, "training_decisions", None)
    treatment = getattr(args, "training_cloud_onset", "live")
    onset = treatment in ("hold-radius", "hold-radius-and-extinction")
    snow = getattr(args, "training_snow_donor", "live") == "hold-trace"
    if mode is None and directory is None:
        if snow:
            raise MpasPortError("--training-snow-donor hold-trace requires a training trajectory")
        if onset:
            raise MpasPortError(f"--training-cloud-onset {treatment} requires a training trajectory")
        return forecast(args)
    if mode not in ("capture", "replay") or directory is None:
        raise MpasPortError("use --training-smooth capture|replay together with --training-decisions DIR")
    if getattr(args, "members", None) or getattr(args, "hosts", None) or "," in str(getattr(args, "samehost_devices", "")):
        raise MpasPortError("cloud decisions are indexed by this trajectory's native column and call order; "
                            "a single trajectory running on one rank is required")
    from . import physics_training_smooth as physics
    tape = Path(directory).expanduser().resolve()
    context = _context(args)
    if onset:
        context["training_cloud_onset"] = treatment
    if snow:
        context["training_snow_donor"] = "hold-trace"
    sidecar = "training-context.json"
    receipt = Path(args.out or ".").resolve() / "training-smooth.json"
    internal_mode = "record" if mode == "capture" else "replay"
    if mode == "capture":
        if tape.exists():
            raise MpasPortError(f"training capture needs a new tape directory: {tape}")
        tape.parent.mkdir(parents=True, exist_ok=True)
    else:
        meta = tape / sidecar
        if not meta.is_file():
            raise MpasPortError(f"incomplete training decision tape: missing {meta}")
        saved = json.loads(meta.read_text())
        if saved.get("case") != context:
            raise MpasPortError(f"training decision tape {tape} belongs to different forecast inputs or settings")
    # Staging and a same-filesystem rename keep partial captures invisible to other forecast arms.
    staging = tempfile.TemporaryDirectory(prefix=".training-decisions-", dir=tape.parent) if mode == "capture" else None
    work = Path(staging.name) / "tape" if staging else tape
    try:
        options = {"hold_new_cloud_radius": True} if onset else {}
        if treatment == "hold-radius-and-extinction":
            options["hold_extinction_radius"] = True
        if snow:
            options["hold_trace_snow_donor"] = True
        session = physics.start(internal_mode, work, **options)
        try:
            rc = forecast(args)
            if rc != 0:
                return rc
            receipt.parent.mkdir(parents=True, exist_ok=True)
            session.finish(receipt)
            if staging:
                table = os.environ.get("WOOF_HEX_SURFACE_FLUX_TABLE")
                saved = {"case": context, "base_flux_sha256": _digest(table) if table else None}
                (work / sidecar).write_text(json.dumps(saved, sort_keys=True, indent=2) + "\n")
                os.rename(work, tape)
            summary = json.loads(receipt.read_text())
            summary.update(tape=str(tape), base_flux_sha256=saved.get("base_flux_sha256"),
                           trajectory_context_sha256=_digest(tape / sidecar))
            receipt.write_text(json.dumps(summary, indent=2) + "\n")
            return rc
        finally:
            session.close()
    finally:
        if staging:
            staging.cleanup()
