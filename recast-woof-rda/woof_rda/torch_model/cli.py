"""``woof rda torch-4dvar`` and ``woof rda torch-frames`` (experimental, opt-in; need the ``torch`` extra)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from ..errors import MissingDataError, RefusedInputError


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise RefusedInputError(f"INVALID ARGUMENT: {message}")


def _hours(text: str) -> float:
    m = re.fullmatch(r"\s*([0-9.]+)\s*(h|hr|hours?)?\s*", text)
    if not m:
        raise RefusedInputError(f"INVALID --window '{text}': give hours, e.g. 6h")
    return float(m.group(1))


def _frame_name(t: dt.datetime) -> str:
    return f"era5_{t:%Y%m%dT%H}Z.nc"


#: NCAR GDEX ds337.0, the GDAS prepBUFR the global ingest reads (CC BY 4.0).
DS337_CITATION = ("NCEP ADP Global Upper Air and Surface Weather Observations (PREPBUFR format) (NCAR GDEX d337000), "
                  "https://doi.org/10.5065/Z83F-N512, CC BY 4.0")


def _obs_citations(obs_dir: Path) -> List[str]:
    """The citations of the observations' sources: those the global ingest's manifest carries (ds351.0's for the
    aircraft dumps) and ds337.0's for a prepBUFR source."""
    try:
        man = json.loads((Path(obs_dir) / "global_obs_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    sources = man.get("sources", {})
    cites = {s["citation"] for s in sources.values() if isinstance(s, dict) and s.get("citation")}
    if any("prepbufr" in str(name).lower() for name in sources):
        cites.add(DS337_CITATION)
    return sorted(cites)


def main_4dvar(argv: Sequence[str], prog: str = "woof rda torch-4dvar") -> int:
    ap = _Parser(prog=prog, description=(
        "4D-Var with a PyTorch forecast model (experimental): RDA's global observations, operators, error model, "
        "balanced background error and L-BFGS solver; the model's adjoint is its torch backward"))
    ap.add_argument("--model", required=True, help="a model of the table (e.g. weathernext2-mini)")
    ap.add_argument("--revision", default=None, help="the model's Hub revision (e.g. '<2023' for the Mini trained "
                                                     "through 2022)")
    ap.add_argument("--start", required=True, help="window start, UTC ISO (e.g. 2023-03-31T09:00:00Z)")
    ap.add_argument("--window", default="6h", help="window length, a whole number of model steps (default 6h)")
    ap.add_argument("--obs", type=Path, default=None, help="observations ingested by the global ingest (the "
                    "global_*.npz folder)")
    ap.add_argument("--obs-raw", type=Path, default=None, help="raw files (prepBUFR .nr, GDAS aircraft dumps, GNSS-RO) "
                    "to ingest for the window into OUT/obs")
    ap.add_argument("--frames", type=Path, required=True, help="folder of frames (era5_YYYYMMDDTHHZ.nc and static.nc, "
                    "as torch-frames writes): the model makes the background from the frames before the window")
    ap.add_argument("--background", type=Path, default=None, help="a background frame at the window start in place "
                    "of the model's forecast from --frames")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-iters", type=int, default=9)
    ap.add_argument("--slot-minutes", type=float, default=60.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--noise-seed", type=int, default=0, help="seed of the one fixed noise vector (default 0)")
    ap.add_argument("--gradient-check", type=int, default=2, help="random directions in the gradient check besides "
                    "the steepest descent (default 2; -1 skips the check)")
    ap.add_argument("--gradient-checkpointing", action="store_true",
                    help="recompute the model's layers and its grid-size modules in the backward (less card "
                         "memory, about one more forward)")
    ap.add_argument("--checkpoint-rows", type=int, default=262144,
                    help="with --gradient-checkpointing, the grid points or edges a row-wise module is recomputed "
                         "for at a time (default 262144)")
    ap.add_argument("--offload-activations", action="store_true",
                    help="keep the model's saved activations in pinned host memory until the backward needs them")
    ap.add_argument("--no-withheld", action="store_true", help="skip the withheld-observation verification")
    ap.add_argument("--nondeterministic", action="store_true",
                    help="let torch use its atomic (faster, not bit-repeatable) backward kernels")
    ap.add_argument("--local-files-only", action="store_true", help="read the model from the local Hub cache only")
    args = ap.parse_args(list(argv))

    from .frames import frame_attr, parse_utc, read_frame
    from .models import load_model
    from .fourdvar import run_torch_4dvar

    if (args.obs is None) == (args.obs_raw is None):
        raise RefusedInputError("give --obs (an ingested folder) or --obs-raw (raw files), one of them")
    t0 = parse_utc(args.start)
    hours = _hours(args.window)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model, revision=args.revision, device=args.device, noise_seed=args.noise_seed,
                       gradient_checkpointing=args.gradient_checkpointing, local_files_only=args.local_files_only,
                       deterministic=not args.nondeterministic, offload_activations=args.offload_activations,
                       checkpoint_rows=args.checkpoint_rows)
    sch = model.schema
    dt_s = sch.time_step_s
    nh = int(model.n_history)
    need = [t0 - dt.timedelta(seconds=dt_s * i) for i in range(nh + 1, 0, -1)]   # oldest first
    paths = [args.frames / _frame_name(t) for t in need]
    for p in paths + [args.frames / "static.nc"]:
        if not p.is_file():
            raise MissingDataError(f"missing frame {p} (write it with `woof rda torch-frames`)")
    keys = list(sch.dynamic_keys)
    before = [read_frame(p, keys) for p in paths]
    static = read_frame(args.frames / "static.nc", list(sch.static_keys), batch=False)
    background = read_frame(args.background, keys) if args.background else None
    obs_dir = args.obs
    if args.obs_raw is not None:
        from ..engines.global_4dvar.obs_ingest import ingest_global_obs

        obs_dir = args.out_dir / "obs"
        t1 = t0 + dt.timedelta(hours=hours)
        ingest_global_obs(args.obs_raw, obs_dir, t0.strftime("%Y-%m-%dT%H:%M:%SZ"), t1.strftime("%Y-%m-%dT%H:%M:%SZ"))
    receipt = run_torch_4dvar(
        model, static=static, history=before[1:], start=args.start, window_hours=hours, obs_dir=obs_dir,
        out_dir=args.out_dir, background=background, background_from=None if background else before,
        slot_minutes=args.slot_minutes, max_iters=args.max_iters, gradient_check_directions=args.gradient_check,
        verify_withheld=not args.no_withheld, deterministic=not args.nondeterministic)
    receipt["inputs"] = {"frames": [str(p) for p in paths], "static": str(args.frames / "static.nc"),
                         "frames_citation": frame_attr(paths[-1], "citation"),
                         "obs": str(obs_dir), "obs_citations": _obs_citations(obs_dir),
                         "command": " ".join([prog] + list(argv))}
    (args.out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")
    s = receipt["solver"]
    print(f"torch-4dvar: J {s['J_init']:.3f} -> {s['J_final']:.3f} ({s['cost_drop_pct']:.2f} %), "
          f"{s['iters_completed']} iterations; receipt {args.out_dir / 'receipt.json'}")
    return 0


def main_maps(argv: Sequence[str], prog: str = "woof rda torch-maps") -> int:
    ap = _Parser(prog=prog, description="Maps of a torch-4dvar run: background, analysis and increment of 500 hPa "
                                        "height, 850 hPa temperature and 2 m temperature at the window start")
    ap.add_argument("--run", type=Path, required=True, help="the run's --out-dir")
    ap.add_argument("--out-dir", type=Path, default=None, help="where the maps go (default RUN/maps)")
    args = ap.parse_args(list(argv))
    if not (args.run / "receipt.json").is_file():
        raise MissingDataError(f"no receipt.json in {args.run}")
    from .maps import draw

    for path in draw(args.run, args.out_dir or args.run / "maps"):
        print(path)
    return 0


def main_frames(argv: Sequence[str], prog: str = "woof rda torch-frames") -> int:
    ap = _Parser(prog=prog, description="ERA5 frames on a table model's grid and levels from the public ARCO-ERA5 store")
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--times", required=True, help="comma-separated UTC ISO times")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args(list(argv))
    from .frames import fetch_era5_frames
    from .models import schema_for

    sch = schema_for(args.model, revision=args.revision, local_files_only=args.local_files_only)
    times = [t.strip() for t in args.times.split(",") if t.strip()]
    man = fetch_era5_frames(times, sch, args.out_dir)
    (args.out_dir / "frames_manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(man["frames"], indent=1))
    return 0
