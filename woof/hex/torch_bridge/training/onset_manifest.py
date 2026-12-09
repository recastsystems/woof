"""Bind a native station derivative to a radius-onset tape captured at the same weights."""
from io import BytesIO
import hashlib
import json
from pathlib import Path

import numpy as np

from .station_provenance import file_sha256


def bind_tape(manifest, tape, record, flux, steps, out):
    context = json.loads((tape / "training-context.json").read_text())
    if context["case"]["files"].get("init") != record["init_sha256"]:
        raise ValueError("cloud-onset capture belongs to another initial forecast")
    forecast = context["case"].get("forecast", {})
    start = record.get("limited_area_case", {}).get("start_time")
    if start and forecast.get("start_time") != start:
        raise ValueError("cloud-onset capture belongs to another forecast start")
    if "dt_s" in record and (float(forecast["dt"]) != float(record["dt_s"]) or
                             abs(3600*float(forecast["hours"]) - steps*float(record["dt_s"])) > 1.e-6):
        raise ValueError("cloud-onset capture and native plan use different windows")
    want = context["base_flux_sha256"]
    if file_sha256(flux) != want:
        # An independent capture uses a single static table. A recorded adjoint plan
        # carries one copy for each step to expose independent source cotangents.
        values = np.load(flux, allow_pickle=False)
        if values.ndim != 3 or len(values) < steps or not np.all(values[:steps].view(np.uint32) == values[0].view(np.uint32)):
            raise ValueError("cloud-onset capture and native slot tables differ")
        stored = BytesIO()
        np.save(stored, np.ascontiguousarray(values[0]), allow_pickle=False)
        if hashlib.sha256(stored.getvalue()).hexdigest() != want:
            raise ValueError("cloud-onset capture belongs to different base weights")
    path = (tape / "physics-decisions.json").resolve()
    flow = json.loads(path.read_text())
    if flow.get("hold_new_cloud_radius") is not True:
        raise ValueError("cloud-onset native derivative requires a radius-holding capture")
    extinction = context["case"].get("training_cloud_onset") == "hold-radius-and-extinction"
    if bool(flow.get("hold_extinction_radius", False)) != extinction:
        raise ValueError("cloud-radius treatment differs between trajectory and physics capture")
    snow = context["case"].get("training_snow_donor") == "hold-trace"
    if bool(flow.get("hold_trace_snow_donor", False)) != snow:
        raise ValueError("snow-donor mode differs between trajectory and physics capture")
    pin = dict(tape=str(path), sha256=file_sha256(path))
    spec = json.loads(manifest.read_text())
    if spec["tempo"].get("mode") != "all":
        raise ValueError("the onset radius projection requires live TEMPO")
    spec["training_cloud_onset"] = pin
    output = out / "training-operator.json"
    output.write_text(json.dumps(spec,indent=2))
    return output, pin["sha256"]
