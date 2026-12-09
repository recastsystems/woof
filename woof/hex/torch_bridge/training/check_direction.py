"""Check the fitted flux direction against independent centered nonlinear forecast pairs."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from .bowen import basis, flux_table
from netCDF4 import Dataset
from .centered_check import check
from .station_loss import match, read_mask, station_loss
from .station_provenance import station_context, validate_station_reverse


def main():
    p = argparse.ArgumentParser()
    for field in ("plan", "obs", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--encoder-device", choices=("cpu", "cuda"), help="Device used to create the signed forcing tables")
    p.add_argument("--station-mask", type=Path, help="Boolean NumPy array used by the matching reverse")
    p.add_argument("--adjoint", type=Path)
    p.add_argument("--training-snow-donor", choices=("live","hold-trace"), default="live")
    p.add_argument("--training-cloud-onset", choices=("live", "hold-radius", "hold-radius-and-extinction"), default="live")
    p.add_argument("--training-smooth", action="store_true",
                   help="Capture the zero-weight cloud decisions, then reuse them for every signed forecast")
    p.add_argument("--update", type=Path, help="Evaluate the epoch's learned weights on this day")
    p.add_argument("--direction", type=float, nargs=2, default=(1.0, 0.35))
    p.add_argument("--bumps", type=float, nargs="+", default=(0.003125, 0.00625, 0.0125, 0.025, 0.05))
    args = p.parse_args()
    if args.training_snow_donor != "live" and not args.training_smooth:
        p.error("a held snow donor needs --training-smooth")
    if args.training_cloud_onset != "live" and not args.training_smooth:
        p.error("a held cloud radius needs --training-smooth")
    if args.training_smooth and args.update:
        p.error("score a fitted update using ordinary forecasts; --training-smooth checks training directions")
    rec = json.loads((args.plan / "record-receipt.json").read_text())
    case = rec["limited_area_case"]
    mask, mask_sha = read_mask(args.station_mask)
    rows = match(case["init"], args.obs, cell_mask=mask)
    encoder_device = args.encoder_device or ("cpu" if args.update else "cuda")
    forecast = rec["forecast_args"]
    start = datetime.strptime(case["start_time"], "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)
    valid = start + timedelta(seconds=rec["steps"] * rec["dt_s"])
    history = "history." + valid.strftime("%Y-%m-%d_%H.%M.%S") + ".nc"
    with Dataset(args.plan.with_suffix(".work") / "fc-a" / history) as ds:
        recorded = {
            f: torch.from_numpy(np.asarray(ds[f][0, :], dtype=np.float32))
            for f in ("t2m", "q2", "surface_pressure")
        }
    baseline_loss = station_loss(recorded, rows).item()
    context = {"station_mask_sha256": mask_sha}
    grad = None
    reverse_has_row_hash = None
    if args.adjoint:
        context = station_context(args.plan, rec, Path(case["init"]), rows, mask_sha)
        native = json.loads(args.adjoint.read_text())
        if bool(native.get("training_cloud_onset_sha256")) != (args.training_cloud_onset != "live"):
            raise ValueError("the adjoint and signed forecasts use different cloud-onset radius treatments")
        gradient = validate_station_reverse(native, context, baseline_loss)
        grad = float(np.dot(gradient, args.direction))
        reverse_has_row_hash = "station_rows_sha256" in native
    inputs = basis(case["init"]).to(encoder_device)
    args.out.mkdir(exist_ok=False, parents=True)
    env = dict(
        os.environ,
        WOOF_HEX_REGIONAL_CONTRACT_DIR=case["contract"],
        WOOF_HEX_MESH_ROWS=case["rows"],
        WOOF_HEX_AOT="off",
        PYTHONHASHSEED="0",
        WOOF_HEX_POOL_RELEASE="0",
        WOOF_HEX_LMEM_RELEASE="0",
        WOOF_HEX_HOIST_LPT="15",
    )
    from woof.hex.ad.record import route as routes

    route = rec.get("route", routes.default())
    env.update(routes.words(route["name"] if isinstance(route, dict) else route))
    direction = torch.tensor(args.direction, dtype=torch.float32, device=encoder_device)
    scores = {}
    t0 = time.monotonic()
    if not args.update and (len(set(args.bumps)) != len(args.bumps) or
                            any(h <= 0 or not np.isfinite(h) for h in args.bumps)):
        p.error("--bumps requires distinct, positive, finite amplitudes")
    offsets = [0.0] + [sign * b for b in args.bumps for sign in (-1, 1)]
    if args.update:
        step = json.loads(args.update.read_text())
        if any(step["old_weights"]):
            raise ValueError("this comparison expects a zero-weight baseline")
        direction = torch.tensor(step["weights"], dtype=torch.float32, device=encoder_device)
        offsets = [1.0]
    tape = (args.out / "base-decisions").resolve()
    for h in offsets:
        sub = args.out / f"weight-{h:+.8f}"
        sub.mkdir()
        table = sub / "flux.npy"
        np.save(table, flux_table(h * direction, inputs).cpu().numpy())
        env["WOOF_HEX_SURFACE_FLUX_TABLE"] = str(table.resolve())
        env["WOOF_HEX_SURFACE_FLUX_RECEIPT"] = str(sub.resolve() / "applied")
        flags = ["--training-smooth", "capture" if h == 0 else "replay",
                 "--training-decisions", str(tape)] if args.training_smooth else []
        if args.training_snow_donor == "hold-trace":
            flags += ["--training-snow-donor", args.training_snow_donor]
        if args.training_cloud_onset != "live":
            flags += ["--training-cloud-onset", args.training_cloud_onset]
        with (sub / "forecast.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-B", "-m", "woof.hex", *forecast, *flags, "--out", str(sub / "forecast")],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        if h == 0 and args.adjoint and args.training_cloud_onset != "live":
            captured = json.loads((sub / "forecast/training-smooth.json").read_text())
            if native.get("training_cloud_onset_sha256") != captured["manifest_sha256"]:
                raise ValueError("the adjoint used a different cloud-onset radius tape")
        if not list(sub.glob("applied.*.json")):
            raise ValueError("forecast produced no surface-flux application receipt")
        with Dataset(sub / "forecast" / history) as ds:
            states = {
                f: torch.from_numpy(np.asarray(ds[f][0, :], dtype=np.float32))
                for f in ("t2m", "q2", "surface_pressure")
            }
        scores[h] = station_loss(states, rows).item()
        if args.training_smooth and h == 0 and any(
                not torch.equal(recorded[key].view(torch.int32), states[key].view(torch.int32)) for key in states):
            raise ValueError("the training capture changed the zero-weight terminal station fields")
        if h == 0 and scores[h] != baseline_loss:
            raise ValueError("independent zero-weight forecast did not reproduce the recorded station loss")
    if args.update:
        report = {
            "cycle": case["start_time"],
            "baseline": baseline_loss,
            "updated": scores[1.0],
            "weights": direction.tolist(),
            "T_count": len(rows),
            "Td_count": int(np.isfinite(rows[:, 2]).sum()),
            "wall_s": time.monotonic() - t0,
        }
        (args.out / "update.json").write_text(json.dumps(report, indent=2))
        return
    differences = {h: (scores[h] - scores[-h]) / (2 * h) for h in args.bumps}
    report = {
        "scores": scores,
        "direction": args.direction,
        "zero_reproduced": True,
        "centered": differences,
        "wall_s": time.monotonic() - t0,
        "adjoint_dot": grad,
        **context,
        "reverse_station_rows_hash_verified": reverse_has_row_hash,
        "encoder_device": encoder_device,
        "temperature_count": len(rows),
        "dewpoint_count": int(np.isfinite(rows[:, 2]).sum()),
        "direction_test": check(scores[0.0], [
            {"h": h, "plus": scores[h], "minus": scores[-h]} for h in args.bumps
        ], "station", grad),
    }
    if args.training_smooth:
        report["training_smooth"] = {"base_decisions": str(tape), "base_station_fields_bitwise_equal": True}
    if grad is not None:
        report["relative_errors"] = {
            h: abs(grad - fd) / max(1.0e-12, abs(fd)) for h, fd in differences.items()
        }
    (args.out / "direction.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
